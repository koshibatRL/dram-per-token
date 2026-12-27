"""Make a small table that finds the words worth an exact product with the output matrix.

The output matrix W of a model turns a state x of 2048 numbers into the scores of 128,000 words. The
table is a product of two smaller matrices, UP times DOWN, that comes close to W x. No other
product of RANK columns has a smaller squared error on average over the states that the model
really has, so far as the texts below show them. (With inputs of covariance C, that is the
singular value decomposition of W C^(1/2).)

Arguments: SERVER MODEL OUT, where SERVER is the llama-server program, and OUT the file to write.
The states come from the answers of the model to the texts of prompts.py. The file has three
tensors: screen_down.weight (F32), screen_up.weight (numbers of 4 bits, four in an I16) and
screen_up.scale (F32, a scale and a bias for each word), as ggml_argmax_screened() in
src/llama_chain_b13728.patch takes them.
"""

import json
import struct
import sys
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))  # before our own modules

from dram_per_token.gguf_sizes import read_tensors  # noqa: E402
from llama_load import Server, answer, start  # noqa: E402
from prompts import PROMPTS  # noqa: E402

RANK = 256
TOKENS = 256  # of every answer
WORDS = 8000  # at once
CUTS = (0.55, 0.65, 0.75, 0.85, 1)  # where to cut off a row, as shares of its largest number
F32, Q6_K, I16 = 0, 14, 25  # as ggml numbers them
ALIGNMENT = 32  # bytes
Array = np.ndarray[Any, np.dtype[Any]]
Tensors = dict[str, tuple[list[int], int, bytes]]  # shape, type, content


def ask(server: Server, path: str, body: dict[str, Any]) -> Any:
    return json.loads(b"".join(server.post(path, body)))


def states(program: str, model: str) -> Array:
    """What the output matrix is multiplied with when the model writes its answers."""
    options = ["-m", model, "-ngl", "99", "-c", "4096", "-np", "1", "--offline", "--no-webui"]
    texts = []
    with start(program, *options) as server:
        for text in chain(*PROMPTS.values()):
            messages = [{"role": "user", "content": text}]
            prompt = ask(server, "/apply-template", {"messages": messages})["prompt"]
            body = {"content": prompt, "add_special": True, "parse_special": True}
            tokens = ask(server, "/tokenize", body)["tokens"]
            texts.append((tokens, answer(server, prompt, TOKENS)["tokens"]))
    options += ["-ub", "4096", "-b", "4096", "--embeddings", "--pooling", "none"]
    found = []
    with start(program, *options) as server:
        for prompt_tokens, tokens in texts:
            body = {"content": prompt_tokens + tokens, "embd_normalize": -1}
            reply = ask(server, "/embedding", body)
            rows = np.array(reply[0]["embedding"], np.float32)
            if len(rows) != len(prompt_tokens) + len(tokens):
                raise RuntimeError("the server did not return the state of every token")
            found.append(rows[len(prompt_tokens) - 1 : -1])
    return np.concatenate(found)


def output_matrix(path: Path) -> Array:
    """The blocks of the matrix, in Q6_K: [words, blocks, bytes]."""
    with path.open("rb") as file:
        metadata, tensors = read_tensors(file)
        align = metadata.get("general.alignment", ALIGNMENT)
        base = (file.tell() + align - 1) // align * align
    tensor = tensors.get("output.weight", tensors["token_embd.weight"])
    if tensor.kind != Q6_K:
        raise SystemExit("only output matrices in Q6_K are supported")
    columns, words = tensor.shape
    return np.memmap(path, np.uint8, "r", base + tensor.offset, (words, columns // 256, 210))


def from_q6(blocks: Array) -> Array:
    """The weights in F32: 128 bytes of low bits, 64 of high bits, 16 scales and a common one."""
    flat = np.asarray(blocks).reshape(-1, 210)
    low, high = flat[:, :128].reshape(-1, 2, 2, 32), flat[:, 128:192].reshape(-1, 2, 32)
    scales = flat[:, 192:208].view(np.int8).astype(np.float32)
    common = flat[:, 208:210].copy().view(np.float16).astype(np.float32)
    values = np.empty((len(flat), 2, 4, 32), np.int8)
    for part in range(4):
        four = (low[:, :, part & 1] >> (4 if part > 1 else 0)) & 15
        values[:, :, part] = four | (((high >> (2 * part)) & 3) << 4)
    weights = (values.reshape(len(flat), 16, 16) - 32) * (scales * common)[:, :, None]
    return weights.reshape(len(blocks), -1).astype(np.float32)


def parts(blocks: Array) -> Iterator[Array]:
    for at in range(0, len(blocks), WORDS):
        yield from_q6(blocks[at : at + WORDS])


def four_bits(up: Array) -> tuple[Array, Array]:
    """Integers q = 0..15 and a scale for each row, so that scale * (q - 7.5) comes close to UP."""
    largest = np.abs(up).max(1, keepdims=True)
    best, scales = np.empty(up.shape, np.uint8), np.empty(len(up), np.float32)
    least = np.full(len(up), np.inf)
    for share in CUTS:
        steps = np.clip(np.floor(up / (largest * share / 7.5)), -8, 7) + 0.5
        scale = (up * steps).sum(1) / (steps * steps).sum(1)  # the best one for these steps
        error = ((scale[:, None] * steps - up) ** 2).sum(1)
        better = error < least
        best[better], scales[better] = steps[better] + 7.5, scale[better]
        least[better] = error[better]
    return best, scales


def factors(blocks: Array, seen: Array, rank: int) -> tuple[Array, Array, Array]:
    """DOWN, UP and a bias, so that UP DOWN x + bias comes close to W x."""
    mean = seen.mean(0, dtype=np.float64)
    size, axes = np.linalg.eigh(np.cov(seen.T, dtype=np.float64))
    size = np.maximum(size, size.max() * 1e-6) + 1e-3 * size.mean()  # for directions hardly seen
    half, back = (axes * np.sqrt(size)) @ axes.T, (axes / np.sqrt(size)) @ axes.T
    gram = np.zeros_like(half)
    for part in parts(blocks):
        gram += (part.T @ part).astype(np.float64)
    _, best = np.linalg.eigh(half @ gram @ half)
    best = best[:, ::-1][:, :rank]
    down, lift = (best.T @ back).astype(np.float32), (half @ best).astype(np.float32)
    up = np.concatenate([part @ lift for part in parts(blocks)])
    middle = np.concatenate([part @ mean.astype(np.float32) for part in parts(blocks)])
    bias = middle - up @ (down @ mean.astype(np.float32))
    spread = up.std(0)  # alike in all columns of UP, for they share a scale
    return down * spread[:, None], up / spread, bias


def write(path: Path, tensors: Tensors) -> None:
    def string(text: str) -> bytes:
        return struct.pack("<Q", len(text)) + text.encode()

    header, data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0), b""
    for name, (shape, kind, content) in tensors.items():
        header += string(name) + struct.pack(f"<I{len(shape)}Q", len(shape), *shape)
        header += struct.pack("<IQ", kind, len(data))
        data += content + bytes(-len(content) % ALIGNMENT)
    path.write_bytes(header + bytes(-len(header) % ALIGNMENT) + data)


def table(down: Array, up: Array, bias: Array) -> Tensors:
    steps, scales = four_bits(up)
    words, rank = up.shape
    packed = steps[:, ::2] | (steps[:, 1::2] << 4)
    both = np.stack([scales, bias], 1).astype(np.float32)
    return {
        "screen_down.weight": ([down.shape[1], rank], F32, down.astype(np.float32).tobytes()),
        "screen_up.weight": ([rank // 4, words], I16, packed.tobytes()),
        "screen_up.scale": ([2, words], F32, both.tobytes()),
    }


def main() -> None:
    server, model, out = sys.argv[1:]
    seen, blocks = states(server, model), output_matrix(Path(model))
    down, up, bias = factors(blocks, seen, RANK)
    write(Path(out), table(down, up, bias))
    print(f"{out}: {Path(out).stat().st_size / 1e6:.1f} MB from {len(seen)} states")


if __name__ == "__main__":
    main()
