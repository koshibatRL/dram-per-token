"""Make models with the shape of well-known ones, whose weights mean nothing.

How long a step takes depends on the shape of a model and hardly on its weights, so there is no need
to fetch ten gigabytes to find out whether a change makes it faster. The matrices get the numbers of
LFM2.5-8B-A1B, one block after the other, in the formats that llama-quantize picks for Q4_K_M. The
settings are those of the small models that test-llama-archs of llama.cpp makes, with the sizes
below.

Arguments: LLAMA, SMALL, SOURCE and OUT, where LLAMA is the folder of llama.cpp, SMALL the folder
with the small models, SOURCE the file of LFM2.5-8B-A1B, and OUT the file to write; its name has to
be one of those in SHAPES.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

LLAMA, SMALL, SOURCE, OUT = map(Path, sys.argv[1:])
sys.path.insert(0, str(LLAMA / "gguf-py"))
import gguf  # noqa: E402

Q4_K = gguf.GGMLQuantizationType.Q4_K
Q6_K = gguf.GGMLQuantizationType.Q6_K
F32 = gguf.GGMLQuantizationType.F32
BLOCK = 256  # weights
BYTES = {Q4_K: 144, Q6_K: 210}  # of a block
SHARE = 1 << 29  # bytes of the source in each format, which the matrices take in turns


class Shape(NamedTuple):
    arch: str
    small: str
    layers: int
    width: int
    heads: int
    key_heads: int
    hidden: int
    words: int
    base: float  # of the rotation
    epsilon: float
    experts: int = 0
    used: int = 0


HEAD = 128  # numbers in each head
SHAPES = {
    "Llama-3.2-3B": Shape("llama", "llama-dense", 28, 3072, 24, 8, 8192, 128256, 5e5, 1e-5),
    "Qwen3-4B": Shape("qwen3", "qwen3-dense", 36, 2560, 32, 8, 9728, 151936, 1e6, 1e-6),
    "OLMoE-1B-7B": Shape("olmoe", "olmoe-moe", 16, 2048, 16, 16, 1024, 50304, 1e4, 1e-5, 64, 8),
    # 8 of its 48 layers, because all of them do not fit into 16 GB
    "Qwen3-30B-A3B-8-layers": Shape(
        "qwen3moe", "qwen3moe-moe", 8, 2048, 32, 4, 768, 151936, 1e6, 1e-6, 128, 8
    ),
}


def main() -> None:
    shape = SHAPES[OUT.name.removesuffix(".part").removesuffix(".gguf")]
    source = gguf.GGUFReader(SOURCE)
    pool = {}
    for kind, size in BYTES.items():
        parts, share = [], SHARE // size * size
        for tensor in source.tensors:
            if tensor.tensor_type == kind and sum(map(len, parts)) < share:
                parts.append(np.asarray(tensor.data).reshape(-1)[:share])
        pool[kind] = np.concatenate(parts)[:share]
    place = dict.fromkeys(pool, 0)
    rng = np.random.default_rng(1)
    writer = gguf.GGUFWriter(OUT, shape.arch)
    sizes = {
        "vocab_size": shape.words,
        "context_length": 8192,
        "embedding_length": shape.width,
        "block_count": shape.layers,
        "feed_forward_length": shape.hidden,
        "expert_count": shape.experts,
        "expert_used_count": shape.used,
        "expert_feed_forward_length": shape.hidden if shape.experts else 0,
        "attention.head_count": shape.heads,
        "attention.head_count_kv": shape.key_heads,
        "attention.layer_norm_rms_epsilon": shape.epsilon,
        "rope.scaling.original_context_length": 8192,
    }
    for name in ("", "_swa"):
        sizes[f"rope.freq_base{name}"] = shape.base
        for key in ("attention.key_length", "attention.value_length", "rope.dimension_count"):
            sizes[key + name] = HEAD
    words = {
        "tokenizer.ggml.tokens": [f"tok_{i}" for i in range(shape.words)],
        "tokenizer.ggml.token_type": [1] * shape.words,
        "tokenizer.ggml.scores": [0.0] * shape.words,
    }
    for key, field in gguf.GGUFReader(SMALL / f"{shape.small}.gguf").fields.items():
        value = words.get(key, sizes.get(key.removeprefix(f"{shape.arch}."), field.contents()))
        if key.startswith("GGUF.") or key == "general.architecture" or value == []:
            continue
        is_list = field.types[0] == gguf.GGUFValueType.ARRAY
        writer.add_key_value(key, value, field.types[0], field.types[-1] if is_list else None)

    def matrix(name: str, kind: gguf.GGMLQuantizationType, *size: int) -> None:
        """The next blocks of the pool. The size is in the order of llama.cpp: columns first."""
        row = size[0] // BLOCK * BYTES[kind]
        need = int(np.prod(size[1:])) * row
        start = place[kind] if place[kind] + need <= len(pool[kind]) else 0
        data = pool[kind][start : start + need]  # not a copy, because the writer keeps them all
        place[kind] = start + need
        writer.add_tensor(name, data.reshape(*reversed(size[1:]), row), raw_dtype=kind)

    def ones(name: str, size: int) -> None:
        writer.add_tensor(name, np.ones(size, dtype=np.float32))

    matrix("token_embd.weight", Q4_K, shape.width, shape.words)
    ones("output_norm.weight", shape.width)
    matrix("output.weight", Q6_K, shape.width, shape.words)
    whole = shape.arch == "olmoe"  # its norms take all heads together
    for layer in range(shape.layers):
        eighth, name = shape.layers // 8, f"blk.{layer}"
        outer = layer < eighth or layer >= 7 * shape.layers // 8
        fine = Q6_K if outer or (layer - eighth) % 3 == 2 else Q4_K
        queries, keys = shape.heads * HEAD, shape.key_heads * HEAD
        ones(f"{name}.attn_norm.weight", shape.width)
        matrix(f"{name}.attn_q.weight", Q4_K, shape.width, queries)
        matrix(f"{name}.attn_k.weight", Q4_K, shape.width, keys)
        matrix(f"{name}.attn_v.weight", fine, shape.width, keys)
        matrix(f"{name}.attn_output.weight", Q4_K, queries, shape.width)
        if shape.arch != "llama":
            ones(f"{name}.attn_q_norm.weight", queries if whole else HEAD)
            ones(f"{name}.attn_k_norm.weight", keys if whole else HEAD)
        ones(f"{name}.ffn_norm.weight", shape.width)
        if shape.experts:
            router = rng.normal(0, 0.05, (shape.experts, shape.width)).astype(np.float32)
            writer.add_tensor(f"{name}.ffn_gate_inp.weight", router)
        end, more = ("_exps", (shape.experts,)) if shape.experts else ("", ())
        matrix(f"{name}.ffn_gate{end}.weight", Q4_K, shape.width, shape.hidden, *more)
        matrix(f"{name}.ffn_up{end}.weight", Q4_K, shape.width, shape.hidden, *more)
        matrix(f"{name}.ffn_down{end}.weight", fine, shape.hidden, shape.width, *more)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
