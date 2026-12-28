from pathlib import Path
from typing import Any

import pytest

from dram_per_token.awake import BLOCKS, IN_BLOCK
from dram_per_token.chain import SEEN
from dram_per_token.chain import texts as chain_texts
from dram_per_token.draft_texts import uses
from dram_per_token.server import (
    BUILDS,
    DAMAGED,
    ONE,
    PLAIN,
    ROW,
    SHORT,
    WHOLE,
    damage,
    load_of,
    questions,
    report_answers,
    report_same,
    texts,
)
from dram_per_token.stages import texts as stages_texts


def test_the_versions_differ_only_in_what_they_are_named_for() -> None:
    table = Path("table.gguf")
    of = {
        name: load_of(build, "LFM2.5-8B-A1B", "answers", table if name == ROW else None, "script")
        for name, build in BUILDS.items()
    }
    assert of[ROW] == [*of[ONE], "--chain", "8", "--chain-table", "table.gguf"]
    ours = [word for word in of[ONE] if "=" not in word]
    assert [word for word in ours if "llama-server" not in word] == [
        word for word in of[PLAIN] if "llama-server" not in word
    ]
    assert len(of[ONE]) == len(ours) + 2  # the settings


def test_texts_are_new_and_questions_follow_them() -> None:
    found = texts()
    assert len(set(found)) == BLOCKS * IN_BLOCK
    assert not set(found) & {*SEEN, *chain_texts(), *stages_texts()}
    assert len(set(questions())) == BLOCKS * SHORT
    assert min(questions()) == len(uses())


def test_damage_changes_only_some_biases(tmp_path: Path) -> None:
    table, copy = tmp_path / "table", tmp_path / "copy"
    table.write_bytes(bytes(3 << 20))
    damage(table, copy)
    old, new = table.read_bytes(), copy.read_bytes()
    changed = {i // 4 for i in range(len(old)) if old[i] != new[i]}
    assert len(changed) == (1 << 20) // 800
    assert all(i % 2 == 1 and i >= (2 << 20) // 4 for i in changed)


def rows(later: float = 1.0) -> list[dict[str, Any]]:
    times = dict(zip(BUILDS, (10.0, 8.0, 5.0), strict=True))
    found = []
    for name, time in times.items():
        for block in reversed(range(BLOCKS)):
            row = {"version": name, "block": block, "valid": True, "made": 1000}
            row["ms"] = time * 1000 * (later if block >= BLOCKS / 2 else 1)
            row |= {"whole_w": 40.0, "short_ms": time * 100, "peak_mb": 200.0}
            row["tokens"] = [[block], [2 if name != ROW or block else 3]]
            row["short_tokens"] = [[1, 2]] * SHORT
            found.append(row)
    return found


def test_report_on_known_times(capsys: pytest.CaptureFixture[str]) -> None:
    assert report_answers(rows())
    text = capsys.readouterr().out
    assert "speed      2.000 (95% 2.000-2.000) FASTER" in text
    assert "questions  1.600 (95% 1.600-1.600) FASTER" in text
    assert "energy     0.500 (95% 0.500-0.500) LESS ENERGY" in text
    assert "the same tokens as one at a time for 15 of 16 A MISTAKE" in text
    assert "the same short_tokens as one at a time for 48 of 48 SAME" in text
    again = rows()[-1] | {"valid": False, "short_tokens": [[1, 9]] * SHORT}
    assert report_answers([*rows(), again])  # its times do not count, but its answers do
    text = capsys.readouterr().out
    assert "the same short_tokens as one at a time for 48 of 54 A MISTAKE" in text


def test_a_run_that_changed_or_stopped_does_not_count(capsys: pytest.CaptureFixture[str]) -> None:
    assert not report_answers(rows(later=1.04))
    assert not report_answers(rows()[1:])
    assert "INVALID" in (text := capsys.readouterr().out) and "INCOMPLETE" in text


def test_conversations_that_differ_are_a_mistake(capsys: pytest.CaptureFixture[str]) -> None:
    one = {"said": {"a": ["x"], "b": ["y"]}, "chains": 0, "missed": 0}
    report_same({ONE: one, WHOLE: one | {"chains": 5}, DAMAGED: one | {"chains": 5}})
    text = capsys.readouterr().out
    assert text.count("SAME") == 1 and "NOT TESTED" in text
    other = {"said": {"a": ["x"], "b": ["z"]}, "chains": 5, "missed": 3}
    report_same({ONE: one, WHOLE: other, DAMAGED: other})
    assert capsys.readouterr().out.count("A MISTAKE: ['b']") == 2
