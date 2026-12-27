import math
from typing import Any

import pytest

from dram_per_token.awake import (
    BLOCKS,
    IN_BLOCK,
    SETTING,
    TOKENS,
    VERSIONS,
    clocks,
    compared,
    load_of,
    long_texts,
    others,
    report_answers,
)


def test_only_the_setting_differs() -> None:
    for name in ("b13728", "ours", "ours, 3 drafts"):
        asleep = load_of("LFM2.5-8B-A1B", VERSIONS[name])
        awake = load_of("LFM2.5-8B-A1B", VERSIONS[f"{name}, awake"])
        assert awake == [asleep[0], SETTING, *asleep[1:]]
        assert ("-md" in asleep) == (name == "ours, 3 drafts")


def test_there_are_enough_long_texts() -> None:
    texts = long_texts()
    assert len(texts) > 3 * BLOCKS * IN_BLOCK
    assert TOKENS == 512 and max(texts) < 224


def test_time_of_other_programs() -> None:
    before = {1: (0, 5.0), 10: (1, 1.0), 11: (10, 1.0), 12: (11, 0.0), 20: (1, 3.0)}
    after = {1: (0, 5.5), 10: (1, 9.0), 11: (10, 9.0), 12: (11, 9.0), 20: (1, 4.0), 21: (1, 7.0)}
    assert others(before, after, 10) == pytest.approx(0.5 + 1 + 7)
    assert clocks()[1][1] > 0


def rows(ms: dict[str, float], watts: dict[str, float], later: float = 1.0) -> list[dict[str, Any]]:
    found = []
    for name in VERSIONS:
        for block in range(BLOCKS):
            for valid in (False, True):
                time = ms.get(name, 10) * (later if block >= BLOCKS / 2 else 1) if valid else 1e9
                row = {"version": name, "block": block, "valid": valid, "made": 1000}
                row |= {"ms": time * 1000, "whole_w": watts.get(name, 40), "gpu_w": 15.0}
                row |= {"tokens": [[1], [2]], "fast_cores": 1.0, "other_cores": 0.1}
                found.append(row)
    return found


def test_report_on_known_times(capsys: pytest.CaptureFixture[str]) -> None:
    ms, watts = {"b13728, awake": 8.0, "ours, awake": 9.9}, {"b13728, awake": 45.0}
    assert report_answers(rows(ms, watts))
    text = capsys.readouterr().out
    assert "speed  1.250 (95% 1.250-1.250) FASTER\n" in text
    assert "energy 0.900 (95% 0.900-0.900) LESS ENERGY\n" in text
    assert "speed  1.010 (95% 1.010-1.010) CHANGES LITTLE" in text
    assert "the same tokens for 16 of 16 texts" in text


def test_interval_over_blocks() -> None:
    logs = [0.00, 0.02, 0.04, 0.06, 0.04, 0.06, 0.08, 0.10]
    tops = [{"block": b, "x": math.exp(v)} for b, v in enumerate(logs)]
    bottoms = [{"block": b, "x": 1.0} for b in range(BLOCKS)]
    found = compared(lambda row: float(row["x"]), tops, bottoms[::-1])
    around = 2.3646 * 0.0320713 / math.sqrt(8)  # t times the standard error
    assert found.value == pytest.approx(math.exp(0.05))
    assert found.low == pytest.approx(math.exp(0.05 - around), rel=1e-5)
    assert found.high == pytest.approx(math.exp(0.05 + around), rel=1e-5)


def test_a_run_that_changed_or_stopped_does_not_count(capsys: pytest.CaptureFixture[str]) -> None:
    assert not report_answers(rows({}, {}, later=1.04))
    assert not report_answers(rows({}, {})[:-1])
    assert "INVALID" in (text := capsys.readouterr().out) and "INCOMPLETE" in text
