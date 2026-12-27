"""What a GGUF model file holds: the bytes of its experts and of everything else."""

import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any, BinaryIO

# Bytes per block and weights per block of the ggml types that the measured files use.
BLOCKS = {
    0: (4, 1),  # F32
    1: (2, 1),  # F16
    2: (18, 32),  # Q4_0
    8: (34, 32),  # Q8_0
    12: (144, 256),  # Q4_K
    13: (176, 256),  # Q5_K
    14: (210, 256),  # Q6_K
    30: (2, 1),  # BF16
}
SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
STRING, ARRAY = 8, 9


@dataclass(frozen=True)
class Sizes:
    experts: int  # bytes of all experts
    used_share: float  # experts that one token uses, of all
    rest: int  # bytes of everything else that a token reads in full

    @property
    def per_token(self) -> float:
        """What one token has to read if it touches only its own experts."""
        return self.rest + self.experts * self.used_share


@dataclass(frozen=True)
class Tensor:
    shape: list[int]
    kind: int
    offset: int  # behind the header, which ends at a multiple of general.alignment

    @property
    def size(self) -> int:
        block_bytes, block = BLOCKS[self.kind]
        return prod(self.shape) // block * block_bytes


def read_header(file: BinaryIO) -> tuple[dict[str, Any], dict[str, int]]:
    """The metadata, and the bytes of every tensor."""
    metadata, tensors = read_tensors(file)
    return metadata, {name: tensor.size for name, tensor in tensors.items()}


def read_tensors(file: BinaryIO) -> tuple[dict[str, Any], dict[str, Tensor]]:

    def scalar(code: str) -> Any:
        return struct.unpack("<" + code, file.read(struct.calcsize("<" + code)))[0]

    def string() -> str:
        return file.read(scalar("Q")).decode()

    def value(kind: int) -> Any:
        if kind == STRING:
            return string()
        if kind == ARRAY:
            inner, count = scalar("I"), scalar("Q")
            read: Callable[[int], Any] = value
            return [read(inner) for _ in range(count)]
        return scalar(SCALARS[kind])

    if file.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    scalar("I")  # version
    tensors, pairs = scalar("Q"), scalar("Q")
    metadata = {}
    for _ in range(pairs):
        key = string()
        metadata[key] = value(scalar("I"))
    found = {}
    for _ in range(tensors):
        name = string()
        shape = [scalar("Q") for _ in range(scalar("I"))]
        found[name] = Tensor(shape, scalar("I"), scalar("Q"))
    return metadata, found


def sizes(path: Path) -> Sizes:
    with path.open("rb") as file:
        metadata, tensors = read_header(file)
    arch = metadata["general.architecture"]
    experts = sum(size for name, size in tensors.items() if "_exps." in name)
    # A separate output matrix means that the embedding table is only looked up, not read through.
    looked_up = tensors["token_embd.weight"] if "output.weight" in tensors else 0
    used = metadata.get(f"{arch}.expert_used_count", 0) / metadata.get(f"{arch}.expert_count", 1)
    return Sizes(experts, used, sum(tensors.values()) - experts - looked_up)


def to_draft(small: Path, large: Path, drafts: int) -> int:
    """Bytes that llama.cpp reads when a DSpark model writes this many drafts at once."""
    with small.open("rb") as file:
        _, own = read_header(file)
    with large.open("rb") as file:
        _, others = read_header(file)
    # The rows of one matrix are only looked up, another one is multiplied once for each draft.
    read = sum(own.values()) - own["markov_w1.weight"] + (drafts - 1) * own["markov_w2.weight"]
    # Keys and values are computed for the new context, too.
    read += sum(size for name, size in own.items() if ".attn_k." in name or ".attn_v." in name)
    if "output.weight" not in own:
        read += others.get("output.weight", others["token_embd.weight"])
    return read


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        found = sizes(Path(argument))
        print(argument, found, f"{found.per_token / 1e9:.3f} GB per token")
