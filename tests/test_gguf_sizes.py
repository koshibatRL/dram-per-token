import struct
from pathlib import Path

from dram_per_token.gguf_sizes import to_draft

F32 = 0


def write(path: Path, tensors: dict[str, int]) -> Path:
    """A GGUF file without metadata or data, only with tensors of so many 4-byte weights."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    for name, weights in tensors.items():
        header += struct.pack("<Q", len(name)) + name.encode()
        header += struct.pack("<IQIQ", 1, weights, F32, 0)
    path.write_bytes(header)
    return path


def test_drafting_reads_the_shared_output_matrix_and_one_matrix_per_draft(tmp_path: Path) -> None:
    own = {"markov_w1.weight": 1000, "markov_w2.weight": 100, "blk.0.attn_k.weight": 10}
    own |= {"blk.0.attn_k_norm.weight": 1, "blk.0.ffn_up.weight": 5}
    draft = write(tmp_path / "draft.gguf", own)
    large = write(tmp_path / "large.gguf", {"token_embd.weight": 7000, "output.weight": 20000})
    tied = write(tmp_path / "tied.gguf", {"token_embd.weight": 7000})
    # w2 for each draft, keys twice, the norm and the rest once, w1 never
    assert to_draft(draft, large, 1) == 4 * (100 + 2 * 10 + 1 + 5 + 20000)
    assert to_draft(draft, large, 3) == 4 * (300 + 2 * 10 + 1 + 5 + 20000)
    assert to_draft(draft, tied, 1) == 4 * (100 + 2 * 10 + 1 + 5 + 7000)
