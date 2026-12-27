from pathlib import Path
from typing import Any

import pytest

from dram_per_token import chain, stages
from dram_per_token.awake import BLOCKS, IN_BLOCK, SETTING
from dram_per_token.chain import PLAIN, TABLE
from dram_per_token.kernels import with_build
from dram_per_token.stages import ALL, AT_ONCE, BUILDS, SCORES, STAGES, THEIRS_AT_ONCE


def test_versions() -> None:
    of = {name: stages.options("LFM2.5-8B-A1B", name, "prompts.txt") for name in BUILDS}
    assert of[PLAIN] == of[STAGES] and of[STAGES][-1] == "1"
    assert of[ALL] == of[TABLE] == chain.options("LFM2.5-8B-A1B", TABLE, "prompts.txt")
    loads = {name: with_build(build, *of[name]) for name, build in BUILDS.items()}
    assert {name for name, load in loads.items() if "LLAMA_STAGES=1" in load} == {STAGES, ALL}
    assert {name for name, load in loads.items() if SETTING in load} == {STAGES, TABLE, ALL}
    assert "llama.cpp-b13728-chain" in loads[TABLE][1]


def test_texts_are_new() -> None:
    found = stages.texts()
    assert len(set(found)) == BLOCKS * IN_BLOCK and all(text % 2 == 0 for text in found)
    assert not set(found) & {*chain.texts(), *chain.SEEN}


def rows(stages_ms: float = 8.0) -> list[dict[str, Any]]:
    times = {PLAIN: 10.0, STAGES: stages_ms, TABLE: 7.5, ALL: 6.0}
    return [
        {"version": name, "block": block, "valid": True, "made": 1000, "missed": 1}
        | {"ms": time * 1000, "whole_w": 40.0, "gpu_w": 15.0, "other_cores": 0.1}
        | {"tokens": [[block] * 200, [2 if name != ALL or block else 3] * 200]}
        for name, time in times.items()
        for block in reversed(range(BLOCKS))
    ]


def test_report_on_known_times(capsys: pytest.CaptureFixture[str]) -> None:
    assert stages.report_answers(rows(stages_ms=10.0))
    text = capsys.readouterr().out
    assert "chains, table, stages / chains, table:\n  speed  1.250 (95% 1.250-1.250) FASTER" in text
    assert "chains, table, stages / b13728:\n  speed  1.667" in text
    assert "stages / b13728:\n  speed  1.000 (95% 1.000-1.000) CHANGES LITTLE" in text
    assert "the same tokens as stages for 15 of 16 texts A MISTAKE" in text
    assert "the same tokens as chains, table for 15 of 16 texts\n" in text


def test_logits_follow_the_answers_of_the_published_version() -> None:
    found = stages.beginnings(rows())
    assert len(found) == BLOCKS * IN_BLOCK and {len(tokens) for tokens in found} == {200}
    assert [tokens[0] for tokens in found[::2]] == list(range(BLOCKS))
    with pytest.raises(RuntimeError):
        stages.beginnings(rows()[1:])


def test_scores_leave_the_prompt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = tmp_path / "prompts.txt"
    asked.write_text("5 6 7\n" * BLOCKS * IN_BLOCK)

    def score(*given: Any) -> list[dict[str, Any]]:
        read = given[2].read_text().splitlines()
        assert all(line.startswith("5 6 7 ") and len(line.split()) == 203 for line in read)
        row = {"surprise": [9.0, 9.0, *[0.5] * 200, 0.0], "kl": [9.0, 9.0, *[0.1] * 200, 9.0]}
        return [row | {"other": [1, 1, *[0] * 200, 1]}] * len(read)

    monkeypatch.setattr(stages, "score", score)
    found = stages.collect_scores("LFM2.5-8B-A1B", str(asked), rows())
    assert set(found) == {PLAIN, *SCORES}
    row = found[STAGES][0]
    assert row == {"surprise": 100.0, "kl": [0.1] * 200, "other": [0] * 200, "tokens": 200}


@pytest.mark.parametrize(
    ("kl", "off", "word"),
    [
        ([0.001, 0.001, 0.002], 0.004, "ROUNDING"),
        ([0.001, 0.001, 0.002], 0.006, "MORE THAN ROUNDING"),
        ([0.001, 0.001, 0.002], -0.006, "MORE THAN ROUNDING"),
        ([0.001, 0.003, 0.003], 0.0, "MORE THAN ROUNDING"),
        ([0.001, 0.001, 0.900], 0.0, "UNDECIDED"),
    ],
)
def test_what_counts_as_rounding(
    kl: list[float], off: float, word: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def scores(kl: list[float], off: float = 0.0) -> list[dict[str, Any]]:
        return [{"tokens": 3, "surprise": 3 * (1 + off), "kl": kl, "other": [0, 0, 1]}] * 16

    usual = [0.001, 0.002, 0.003]
    assert stages.rounding(kl, usual, off) == word
    found = dict.fromkeys(SCORES, scores(usual)) | {PLAIN: scores([0.0] * 3)}
    found |= {STAGES: scores(kl, off), THEIRS_AT_ONCE: scores([0.1] * 3)}
    stages.report_scores(found)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith(f"{STAGES}: ") and lines[-1].endswith(f"for 16 {word}")
    assert lines[2].endswith("MORE THAN ROUNDING") and AT_ONCE in lines[1]
