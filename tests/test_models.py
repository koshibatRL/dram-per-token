import json
import subprocess

import pytest

from dram_per_token.measure import LOAD, ask, load_program
from dram_per_token.models import LARGE, SMALL, command

needs_models = pytest.mark.skipif(
    not (LARGE.exists() and SMALL.exists()), reason="run `make dram-share` once to fetch them"
)


def test_our_own_load_matches_the_cpu() -> None:
    done = subprocess.run([*LOAD, "--check"], capture_output=True, text=True)
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert len(lines) == 24  # 4 kinds of arithmetic, 3 orders, 2 widths
    assert [line for line in lines if not line["ok"]] == []


@needs_models
@pytest.mark.parametrize("bits", [8, 4])
def test_drafts_change_neither_the_results_nor_what_a_pass_reads(bits: int) -> None:
    with load_program(command(bits)) as process:
        assert process.stdout is not None
        ready = json.loads(process.stdout.readline())
        assert ask(process, "check 0")["worst_error"] < 0.01
        one, five, four = (ask(process, name, 1) for name in ("verify 1", "verify 5", "draft 4"))
        plain, drafted = (ask(process, name) for name in ("a0 0", "a4 0"))
    # The weights as stored on disk plus 256 tokens of KV cache: layers * 2 * heads * 128 * 2 bytes.
    cache = 256 * 36 * 2 * 2 * 128 * 2
    size = (LARGE / "model.safetensors").stat().st_size
    if bits == 8:
        assert ready["large"] == pytest.approx(size + cache, rel=1e-4)
    else:
        assert ready["large"] == pytest.approx((size + cache) * 0.53, rel=0.01)
    assert one["bytes"] / one["sweeps"] == five["bytes"] / five["sweeps"] == ready["large"]
    assert four["bytes"] / four["sweeps"] == 4 * ready["small"]
    # The answer is the same with drafts, and every pass of the large model adds one token to it.
    assert drafted["tokens"] == plain["tokens"]
    assert len(drafted["tokens"]) - 1 <= drafted["accepted"] + drafted["passes"] <= 64 + 1
    assert drafted["passes"] < plain["passes"] == 65
    assert drafted["bytes"] == pytest.approx(
        drafted["passes"] * ready["large"] + drafted["drafted"] * ready["small"], rel=0.01
    )
