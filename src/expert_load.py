"""Run mixture-of-experts layers with random weights and report exactly when they ran.

Only the shapes come from real models: how many experts, how large, and how many a token uses. The
layer is mlx-lm's own. Argument: a key of SHAPES. Commands on stdin:
  "experts BITS TOKENS CHOICE MS"  one pass over TOKENS tokens through every layer. CHOICE says how
        their experts relate: "different" (no expert twice), "same" (all tokens use the same ones)
        or a number, the chance that a token repeats an expert of the token before
  "rows BITS TOKENS - MS"  one ordinary matrix of the same size as each layer, for all tokens
  "idle N MS"  nothing runs
"""

import json
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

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
            y = x + 1e-3 * layer(y, ids).sum(-2)  # each layer waits for the one before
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
    else:
        result = measure(kind, int(rest[0]), int(rest[1]), rest[2], float(duration))
    print(json.dumps(result), flush=True)
