from typing import Any

import pytest

from dram_per_token.awake import BLOCKS, IN_BLOCK, SETTING
from dram_per_token.chain import BUILDS, SEEN, TABLE, options, report_answers, texts
from dram_per_token.draft_texts import uses
from dram_per_token.kernels import with_build


def test_the_versions_differ_only_in_what_they_are_named_for() -> None:
    of = {name: options("LFM2.5-8B-A1B", name, "prompts.txt") for name in BUILDS}
    assert of["b13728"] == of["ours"] and of["ours"][-1] == "1"
    assert of["chains"] == [*of["ours"][:-1], "8"]
    assert of[TABLE][:-1] == of["chains"] and of[TABLE][-1].endswith("/chain/LFM2.5-8B-A1B.gguf")
    assert SETTING not in with_build(BUILDS["b13728"], *of["b13728"])
    assert all(SETTING in with_build(BUILDS[name], *of[name]) for name in list(BUILDS)[1:])


def test_texts_are_new_to_the_table_and_the_trials() -> None:
    found = texts()
    assert len(set(found)) == BLOCKS * IN_BLOCK
    assert all(text % 2 == 0 and text < len(uses()) for text in found)
    assert not set(found) & set(SEEN)


def rows(later: float = 1.0) -> list[dict[str, Any]]:
    times = dict(zip(BUILDS, (10.0, 9.0, 8.8, 8.0), strict=True))
    found = []
    for name, time in times.items():
        for block in reversed(range(BLOCKS)):
            row = {"version": name, "block": block, "valid": True, "made": 1000, "missed": 1}
            row["ms"] = time * 1000 * (later if block >= BLOCKS / 2 else 1)
            row |= {"whole_w": 40.0, "gpu_w": 15.0, "other_cores": 0.1}
            row["tokens"] = [[block], [2 if name != TABLE or block else 3]]
            found.append(row)
    return found


def test_report_on_known_times(capsys: pytest.CaptureFixture[str]) -> None:
    assert report_answers(rows())
    text = capsys.readouterr().out
    assert "speed  1.125 (95% 1.125-1.125) FASTER" in text
    assert "speed  1.250 (95% 1.250-1.250) FASTER" in text
    assert "energy 0.800 (95% 0.800-0.800) LESS ENERGY" in text
    assert "chains: the same tokens as ours for 16 of 16 texts" in text
    assert "chains, table: the same tokens as ours for 15 of 16 texts" in text
    assert "8 of  8000 tokens" in text


def test_a_run_that_changed_or_stopped_does_not_count(capsys: pytest.CaptureFixture[str]) -> None:
    assert not report_answers(rows(later=1.04))
    assert not report_answers(rows()[1:])
    assert "INVALID" in (text := capsys.readouterr().out) and "INCOMPLETE" in text
