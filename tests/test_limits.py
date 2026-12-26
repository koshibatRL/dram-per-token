import json

import pytest

from dram_per_token.counters import ROOT
from dram_per_token.limits import (
    DIFFERENT,
    ENVIRONMENT,
    EXPERTS,
    LAYERS,
    SAME,
    agreed,
    command,
    judge_limit,
)
from dram_per_token.measure import Ratio, ask, load_program

ready = (ROOT / "build" / ENVIRONMENT / "ready").exists()
FEWER = Ratio(0.2, 0.19, 0.21)


def test_time_has_to_follow_the_bytes_before_dram_is_named() -> None:
    assert judge_limit(FEWER, Ratio(0.5, 0.48, 0.52)) == "DRAM"
    assert judge_limit(FEWER, Ratio(0.95, 0.93, 0.97)) == "NOT DRAM"
    assert judge_limit(FEWER, Ratio(0.85, 0.8, 0.9)) == "UNDECIDED"
    # When the bytes stay the same, an unchanged time says nothing about DRAM.
    assert judge_limit(Ratio(0.98, 0.97, 0.99), Ratio(1.0, 0.99, 1.01)) == "UNDECIDED"


def test_blocks_that_disagree_give_no_verdict() -> None:
    assert agreed(["DRAM", "DRAM"]) == "DRAM"
    assert agreed(["DRAM", "NOT DRAM"]) == "UNDECIDED"


@pytest.mark.skipif(not ready, reason="run `make limits` once to fetch mlx-lm")
@pytest.mark.parametrize("shape", EXPERTS)
def test_expert_layers_count_what_was_asked_of_them(shape: str) -> None:
    with load_program(command(shape)) as process:
        assert process.stdout is not None
        inner, experts, used, layers = json.loads(process.stdout.readline())["shape"]
        answers = {name: ask(process, name, 1) for name in LAYERS}
    # Three matrices per expert, 4 bits a weight, and a scale and a bias for every 64 weights.
    expert = 3 * 2048 * inner * (4 + 2 * 16 / 64) / 8
    for tokens in (5, 8):
        for choice, distinct in ((DIFFERENT, tokens * used), (SAME, used)):
            found = answers[f"experts 4 {tokens} {choice}"]
            assert found["bytes"] / found["sweeps"] == tokens * used * layers * expert
            assert found["distinct_bytes"] == pytest.approx(distinct * layers * expert)
    mixed = answers["experts 4 8 0.45"]
    assert used * layers * expert < mixed["distinct_bytes"] < 8 * used * layers * expert
    rows = answers["rows 4 8 -"]
    assert rows["bytes"] / rows["sweeps"] == pytest.approx(experts * layers * expert * 2 / 3)
