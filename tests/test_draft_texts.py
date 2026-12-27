import json
from collections import Counter
from typing import Any

import pytest

from dram_per_token import draft_texts
from dram_per_token.draft_texts import (
    BLOCKS,
    DRAFTED,
    LEANER,
    NONE,
    VERSIONS,
    Times,
    forward,
    moved,
    part,
    report,
    uses,
)
from llama_load import wide_prompts

SHARES = {  # percent, table 1 of https://arxiv.org/abs/2203.02155
    **{"generation": 45.6, "open question answering": 12.4, "brainstorming": 11.2, "chat": 8.4},
    **{"rewrite": 6.6, "summarization": 4.2, "classification": 3.5, "other": 3.5},
    **{"closed question answering": 2.6, "extraction": 1.9},
}


def test_texts_are_as_common_as_in_the_paper() -> None:
    kinds, prompts = uses(), wide_prompts()
    assert len(kinds) == len(prompts) == len(set(prompts)) == 224
    counted = Counter(kinds)
    assert {kind: round(share * 224 / 100) for kind, share in SHARES.items()} == counted


def test_a_check_belongs_to_the_place_where_it_begins() -> None:
    assert part("4132", 0, 1024) == (10, 4)
    assert part("4132", 0, 5) == (5, 2)  # begin at 0 and 4
    assert part("4132", 5, 1024) == (5, 2)  # begin at 5 and 8
    assert forward([(10, 4), (5, 2)]) == 2.5


def test_every_check_of_an_answer_is_found() -> None:
    """Checks with 3, 1 and 4 tokens after the first token; one token has no text of its own."""
    progress = [[1, 0], [2, 3], [4, 3], [5, 6], [6, 9], [7, 9], [8, 9], [9, 9]]
    times = [ms * 1_000_000 for ms in (100, 130, 130, 150, 190, 190, 190, 190)]
    assert moved(progress, times, ended=True) == {"steps": "314", "ms": 90}
    # At a limit the last check may lack tokens, so it does not count.
    assert moved(progress, times, ended=False) == {"steps": "31", "ms": 50}


def counts(steps: str) -> list[dict[str, Any]]:
    return [{"number": t, "steps": steps, "thought": 10, "ended": True} for t in range(224)]


def timed(ms: dict[str, float], later: float = 1.0) -> list[dict[str, Any]]:
    """Every check takes the given time; those of the second half of the run `later` times that."""
    rows = []
    for version in VERSIONS:
        for block in range(BLOCKS):
            for valid in (False, True):
                time = ms[version] * (later if block >= BLOCKS / 2 else 1) if valid else 1e9
                row = {"version": version, "block": block, "number": block, "valid": valid}
                row |= {"checks": 20, "ms": 20 * time, "tokens": [1, 2], "fast_cores": 0.5}
                rows.append(row)
    return rows


def test_report_on_known_times(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(draft_texts, "DRAWS", 40)
    known = Times(timed({NONE: 10.0, DRAFTED: 25.0, LEANER: 20.0}))
    assert report(counts("4132"), known)  # 2.5 tokens per check
    first, second = capsys.readouterr().out.split(f"\n{LEANER}: ")
    assert f"{DRAFTED}: pays from 2.500 (95% 2.500-2.500) tokens per check" in first
    assert "speed against none, all answers: 1.000 (95% 1.000-1.000) UNDECIDED" in first
    assert "speed against none, all answers: 1.250 (95% 1.250-1.250) FASTER" in second
    assert "faster for 1.000 (95% 1.000-1.000) of the texts" in second
    assert "speed of a check: 1.250" in second
    assert "the same tokens for 12 of 12" in second


def test_drafts_only_where_they_pay(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Half of the texts take 4 tokens per check and half take 1, where 2 are needed."""
    monkeypatch.setattr(draft_texts, "DRAWS", 40)
    mixed = [*counts("44")[:112], *counts("11111111")[112:]]
    report(mixed, Times(timed({NONE: 10.0, DRAFTED: 20.0, LEANER: 20.0})))
    # 8 tokens take 2 checks, worth 4 tokens, in the first half, and 8 tokens without drafts later
    assert f"only for the texts where they pay: {16 / (4 + 8):.3f}" in capsys.readouterr().out


def test_a_computer_that_changes_makes_the_run_invalid(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(draft_texts, "DRAWS", 40)
    assert not report(
        counts("4132"), Times(timed({NONE: 10.0, DRAFTED: 25.0, LEANER: 20.0}, later=1.05))
    )
    assert "INVALID" in capsys.readouterr().out


def test_a_run_that_stopped_midway_has_no_result(capsys: pytest.CaptureFixture[str]) -> None:
    rows = timed({NONE: 10.0, DRAFTED: 25.0, LEANER: 20.0})
    assert not report(counts("4132"), Times(rows[:-1]))
    assert not report(counts("4132")[:-1], Times(rows))
    assert capsys.readouterr().out.count("INCOMPLETE") == 2


def test_an_earlier_run_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "draft_texts.json"
    out.write_text(json.dumps({"LFM2.5-8B-A1B": {"counts": "the first run"}}))
    monkeypatch.setattr(draft_texts, "OUT", out)
    monkeypatch.setattr(draft_texts, "count", lambda _, rows, save: (rows.append("new"), save()))
    monkeypatch.setattr("sys.argv", ["", "counts", "LFM2.5-8B-A1B"])
    draft_texts.main()
    saved = json.loads(out.read_text())["LFM2.5-8B-A1B"]
    assert saved["earlier"] == ["the first run"]
    assert saved["counts"]["rows"] == ["new"]
