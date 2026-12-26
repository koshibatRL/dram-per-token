"""One token and eight tokens through the same large matrix, in 8 and in 4 bits.

uv run python -m dram_per_token.profile examples/quantized_matmul.py
"""

import mlx.core as mx

ROWS, COLUMNS, MATRICES = 8192, 4096, 60  # together 1 to 2 GB, so that a step takes long enough


def matrices(bits: int) -> list[tuple[mx.array, ...]]:
    made = [
        mx.quantize(mx.random.normal((ROWS, COLUMNS)).astype(mx.float16), 64, bits)
        for _ in range(MATRICES)
    ]
    mx.eval(made)
    return [tuple(one) for one in made]


def multiply(bits: int, tokens: int) -> None:
    y = inputs[tokens]
    for weights in quantized[bits]:
        z = mx.quantized_matmul(y, *weights, transpose=True, group_size=64, bits=bits)
        y = inputs[tokens] + 1e-3 * z[:, :COLUMNS]  # the next matrix waits for this one
    mx.eval(y)


quantized = {bits: matrices(bits) for bits in (8, 4)}
inputs = {tokens: mx.random.normal((tokens, COLUMNS)).astype(mx.float16) for tokens in (1, 8)}
mx.eval(inputs)
steps = {
    f"{bits} bits, {tokens} token{'s' if tokens > 1 else ''}": (
        lambda bits=bits, tokens=tokens: multiply(bits, tokens)
    )
    for bits in (8, 4)
    for tokens in (1, 8)
}
