import json

import pytest

from dram_per_token.measure import Ratio, Run, ask, load_program
from dram_per_token.speculative import (
    DECIDING,
    LARGE,
    MAX_ERROR,
    ONE,
    SETUPS,
    SMALL,
    command,
    judge_reads,
    judge_time,
    reads,
    times,
)

READY = LARGE.exists() and SMALL.exists()
needs_models = pytest.mark.skipif(not READY, reason="run `make speculative` once to fetch them")


def passes(gigabytes: float, ms: float) -> list[Run]:
    return [Run(1e9, gigabytes * 4e9, 0.1, 4, ms, 0.0, (0.0,)) for _ in range(3)]


def test_reads_and_time_are_judged_separately() -> None:
    runs = {ONE: passes(3.0, 20.0), DECIDING: passes(3.03, 40.0)}
    assert judge_reads(reads(runs, DECIDING)) == "ONE READ"
    assert judge_time(times(runs, DECIDING)) == "LONGER"


def test_an_interval_across_the_limit_stays_undecided() -> None:
    assert judge_reads(Ratio(1.04, 1.02, 1.06)) == "UNDECIDED"
    assert judge_reads(Ratio(1.2, 1.1, 1.3)) == "MORE READS"
    assert judge_time(Ratio(1.1, 1.05, 1.15)) == "UNDECIDED"
    assert judge_time(Ratio(1.05, 1.02, 1.09)) == "ABOUT THE SAME"


@needs_models
@pytest.mark.parametrize("setup", SETUPS)
def test_one_pass_gives_the_same_result_as_single_passes(setup: str) -> None:
    environment, bits = SETUPS[setup]
    with load_program(command(environment, bits)) as process:
        assert process.stdout is not None
        ready = json.loads(process.stdout.readline())
        assert ask(process, "check 0")["worst_error"] < MAX_ERROR
        one, five, four = (ask(process, name, 1) for name in (ONE, DECIDING, "draft 4"))
        plain, drafted = (ask(process, name) for name in ("k0 0", "k4 0"))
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
