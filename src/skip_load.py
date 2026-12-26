"""Run the public sparse kernel on request and report exactly when it ran.

Written for mlx-teal-quant-sparse. Its functions are called unchanged on the same matrices that its
own benchmark uses. Commands on stdin: "KIND PERCENT MS", where KIND is true, bare, fake, idle,
check or one of the other variants that the kernel's author provides.
"""

import json
import math
import sys
import time
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from metal_quant_sparse_gemv import (
    _HEADER,
    _Q4_T256_SG16_SOURCE,
    dequantize_transposed_4bit,
    metal_q4_sparse_gemv,
    quantize_transposed_4bit,
)

MATRICES = 32
ROWS, COLS = 9216, 2560
VARIANT = "t256_sg16"
OTHER_VARIANTS = ("t256_sg8", "t256", "t128", "t128_sg8")
WARMUP_MS = 40  # the GPU clock settles within 20 ms on mains power
QUIET_S = 0.01  # nothing runs just before and after, so the counters settle

# The same kernel without its reads of the scales, to see what those reads add.
READ_SCALE = "const half2 s_ = sb_h2[size_t(k_) * size_t(NG) + size_t(g_idx)];"
assert _Q4_T256_SG16_SOURCE.count(READ_SCALE) == 1
bare_kernel = mx.fast.metal_kernel(
    name="q4_t256_sg16_without_scales",
    input_names=["x", "w_q", "sb", "thr_buf"],
    output_names=["y"],
    header=_HEADER,
    source=_Q4_T256_SG16_SOURCE.replace(READ_SCALE, "const half2 s_ = half2(0.01h, 0.0h);"),
)

mx.random.seed(2026)
x = mx.random.normal((1, COLS)).astype(mx.bfloat16)
x_abs = np.abs(np.array(x.astype(mx.float32))).reshape(-1)
sparse, dense = [], []
for _ in range(MATRICES):
    w = (mx.random.normal((ROWS, COLS)) * 0.02).astype(mx.bfloat16)
    linear = nn.Linear(COLS, ROWS, bias=False)
    linear.weight = w
    sparse.append(quantize_transposed_4bit(w))
    dense.append(nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4))
    mx.eval(sparse[-1], dense[-1].parameters())
del w, linear
mx.clear_cache()


def threshold(percent: float) -> float:
    return float(np.quantile(x_abs, percent / 100)) if percent else 0.0


def bare(weights: mx.array, scales: mx.array, limit: mx.array) -> mx.array:
    return bare_kernel(
        inputs=[x, weights, scales, limit],
        grid=(ROWS // 256 * 32, 16, 1),
        threadgroup=(32, 16, 1),
        output_shapes=[(1, ROWS)],
        output_dtypes=[mx.bfloat16],
    )[0]


def prepare(kind: str, percent: float) -> tuple[Callable[[], list[mx.array]], int]:
    """Return one sweep over all matrices and the bytes it should read."""
    limit = threshold(percent)
    if kind != "fake":
        variant = kind if kind in OTHER_VARIANTS else VARIANT
        buffer = mx.array([limit], dtype=mx.float32)
        mx.eval(buffer)
        active = int(np.sum(x_abs >= limit))
        parts = sparse[0][:1] if kind == "bare" else sparse[0]
        row_bytes = sum(part.nbytes // COLS for part in parts)
        expected = MATRICES * (active * row_bytes + x.nbytes)
        if kind == "bare":
            return lambda: [bare(w, s, buffer) for w, s in sparse], expected
        return lambda: [metal_q4_sparse_gemv(x, w, s, buffer, variant) for w, s in sparse], expected

    def fake() -> list[mx.array]:
        zero = mx.zeros((), dtype=x.dtype)
        zeroed = mx.where(mx.abs(x) >= limit, x, zero) if limit > 0 else x
        return [layer(zeroed) for layer in dense]

    layer_bytes = sum(dense[0][name].nbytes for name in ("weight", "scales", "biases"))
    return fake, MATRICES * (layer_bytes + x.nbytes)


def run(kind: str, percent: float, milliseconds: float) -> dict[str, object]:
    if kind == "idle":
        start = time.monotonic_ns()
        time.sleep(milliseconds / 1e3)
        return {"t0_ns": start, "t1_ns": time.monotonic_ns(), "bytes": 0}
    sweep, expected = prepare(kind, percent)
    time.sleep(QUIET_S)
    marks = [time.monotonic_ns()]
    while marks[-1] - marks[0] < (WARMUP_MS + milliseconds) * 1e6:
        mx.eval(sweep())
        marks.append(time.monotonic_ns())
    settled = np.diff([mark for mark in marks if mark - marks[0] >= WARMUP_MS * 1e6])
    time.sleep(QUIET_S)
    return {
        "t0_ns": marks[0],
        "t1_ns": marks[-1],
        "bytes": expected * (len(marks) - 1),
        "sweeps": len(marks) - 1,
        "sweep_ms": float(np.median(settled)) / 1e6 if len(settled) else math.nan,  # interrupted
    }


def check() -> dict[str, object]:
    """Compare the kernel with an ordinary product of the same weights and the zeroed input."""
    worst = 0.0
    weights, scales = sparse[0]
    full = dequantize_transposed_4bit(weights, scales).astype(mx.float32)
    for percent in (0, 20, 30, 40, 50, 60, 70):
        limit = threshold(percent)
        buffer = mx.array([limit], dtype=mx.float32)
        got = metal_q4_sparse_gemv(x, weights, scales, buffer, VARIANT).astype(mx.float32)
        want = (
            mx.where(mx.abs(x) >= limit, x, mx.zeros((), dtype=x.dtype)).astype(mx.float32) @ full
        )
        worst = max(worst, float(mx.abs(got - want).max() / mx.abs(want).max()))
    return {"worst_error": worst}


print(json.dumps({"mlx": mx.__version__}), flush=True)
for line in sys.stdin:
    command, amount, duration = line.split()
    answer = check() if command == "check" else run(command, float(amount), float(duration))
    print(json.dumps(answer), flush=True)
