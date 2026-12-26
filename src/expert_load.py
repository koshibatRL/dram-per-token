"""Run mixture-of-experts layers with random weights and report exactly when they ran.

Only the shapes come from real models: how many experts, how large, and how many a token uses. The
layer is mlx-lm's own. Argument: a key of SHAPES. Commands on stdin:
  "experts BITS TOKENS CHOICE MS"  one pass over TOKENS tokens through every layer. CHOICE says how
        their experts relate: "different" (no expert twice), "same" (all tokens use the same ones)
        or a number, the chance that a token repeats an expert of the token before
  "rows BITS TOKENS - MS"  one ordinary matrix of the same size as each layer, for all tokens
  "grouped BITS TOKENS CHOICE MS"  the same as "experts", with the kernel in grouped.py
  "check BITS TOKENS CHOICE MS"  errors of both kernels against 32-bit floating point
  "idle N MS"  nothing runs
"""

import json
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

from grouped import switch_glu
from timed import idle, run

GROUP = 64
WIDTH = 2048
SETS = 6  # different choices of experts, so that no pass finds the experts of the one before
SHAPES = {  # width inside an expert, experts, experts per token, layers
    "LFM2.5-8B-A1B": (1792, 32, 4, 6),
    "MiniCPM5-15B-A2.5B": (512, 160, 16, 4),
}


def build(bits: int) -> list[SwitchGLU]:
    made = []
    for _ in range(layers):
        layer = SwitchGLU(WIDTH, inner, experts)
        layer.set_dtype(mx.float16)
        nn.quantize(layer, GROUP, bits)
        mx.eval(layer.parameters())
        made.append(layer)
    mx.clear_cache()
    return made


def choose(tokens: int, choice: str) -> np.ndarray:
    """The experts of each token, one row per token."""
    if choice == "different":
        return rng.permutation(experts)[: tokens * used].reshape(tokens, used)
    rows = [rng.choice(experts, used, replace=False)]
    while len(rows) < tokens:
        kept = used if choice == "same" else rng.binomial(used, float(choice))
        others = np.setdiff1d(np.arange(experts), rows[-1])
        repeated = rng.choice(rows[-1], kept, replace=False)
        rows.append(np.concatenate([repeated, rng.choice(others, used - kept, replace=False)]))
    return np.stack(rows)


def stacked(part: nn.Module) -> list[mx.array]:
    return [a.reshape(-1, a.shape[-1]) for a in (part.weight, part.scales, part.biases)]


def measure(kind: str, bits: int, tokens: int, choice: str, ms: float) -> dict[str, object]:
    model = models[bits]
    x = mx.random.normal((1, tokens, WIDTH)).astype(mx.float16)
    sets = [[choose(tokens, choice) for _ in model] for _ in range(SETS)] if kind != "rows" else []
    chosen = [[mx.array(ids[None]) for ids in one] for one in sets]
    turn = 0

    def experts_pass(_: int) -> None:
        nonlocal turn
        y = x
        for layer, ids in zip(model, chosen[turn % SETS], strict=True):
            z = switch_glu(layer, y, ids) if kind == "grouped" else layer(y, ids)
            y = x + 1e-3 * z.sum(-2)  # each layer waits for the one before
        turn += 1
        mx.eval(y)

    def rows_pass(_: int) -> None:
        y = x
        for matrices in dense[bits]:
            for matrix in matrices:
                z = mx.quantized_matmul(y, *matrix, transpose=True, group_size=GROUP, bits=bits)
                y = x + 1e-3 * z[..., :WIDTH]
        mx.eval(y)

    expert_bytes = sum(a.nbytes for a in arrays(model[0])) // experts
    if kind == "rows":
        action, distinct = rows_pass, float(experts)
        whole = sum(a.nbytes for matrices in dense[bits] for matrix in matrices for a in matrix)
        expected = whole
    else:
        action, distinct = experts_pass, np.mean([len(np.unique(i)) for one in sets for i in one])
        expected = tokens * used * layers * expert_bytes
    mx.eval(x, chosen)
    for _ in range(SETS):
        action(0)
    return run(action, 0, expected, ms) | {
        "distinct_bytes": float(distinct * layers * expert_bytes)
    }


def arrays(layer: SwitchGLU) -> list[mx.array]:
    parts = (layer.gate_proj, layer.up_proj, layer.down_proj)
    return [a for part in parts for a in (part.weight, part.scales, part.biases)]


def check(bits: int, tokens: int, choice: str) -> dict[str, object]:
    """Largest error over the layers, relative to the size of the exact result."""
    x = mx.random.normal((1, tokens, WIDTH)).astype(mx.float16)
    exact = x[0].astype(mx.float32)[:, None, :, None]
    errors: dict[str, list[float]] = {"mlx_lm": [], "grouped": []}
    for layer in models[bits]:
        ids = mx.array(choose(tokens, choice)[None])
        gate, up, down = (
            mx.dequantize(
                part.weight[ids[0]],
                part.scales[ids[0]].astype(mx.float32),
                part.biases[ids[0]].astype(mx.float32),
                group_size=GROUP,
                bits=bits,
            )
            for part in (layer.gate_proj, layer.up_proj, layer.down_proj)
        )
        want = (down @ (nn.silu(gate @ exact) * (up @ exact)))[..., 0]
        for name, got in (("mlx_lm", layer(x, ids)), ("grouped", switch_glu(layer, x, ids))):
            error = mx.linalg.norm(got[0].astype(mx.float32) - want) / mx.linalg.norm(want)
            errors[name].append(float(error))
    return {name: max(found) for name, found in errors.items()}


inner, experts, used, layers = SHAPES[sys.argv[1]]
rng = np.random.default_rng(0)
mx.random.seed(0)
mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
models = {bits: build(bits) for bits in (4, 8)}
# Matrices that take WIDTH numbers in: the same weights, but every token uses all of them.
dense = {
    bits: [[stacked(layer.gate_proj), stacked(layer.up_proj)] for layer in model]
    for bits, model in models.items()
}
mx.eval(dense)
print(json.dumps({"mlx": mx.__version__, "shape": SHAPES[sys.argv[1]]}), flush=True)
for line in sys.stdin:
    kind, *rest, duration = line.split()
    if kind == "idle":
        result = idle(float(duration))
    elif kind == "check":
        result = check(int(rest[0]), int(rest[1]), rest[2])
    else:
        result = measure(kind, int(rest[0]), int(rest[1]), rest[2], float(duration))
    print(json.dumps(result), flush=True)
