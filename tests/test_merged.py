import math
from pathlib import Path
from typing import Any

import pytest

from dram_per_token import chain, merged, stages
from dram_per_token.awake import BLOCKS, SETTING
from dram_per_token.chain import PLAIN, TABLE
from dram_per_token.kernels import Build, with_build
from dram_per_token.measure import Ratio
from dram_per_token.merged import ALL, BUILDS, HAND, ONE, SPEEDS_OF, UNMERGED


def test_versions() -> None:
    of = {name: merged.options("LFM2.5-8B-A1B", name, "prompts.txt") for name in BUILDS}
    assert of[PLAIN] == of[ONE] and of[ONE][-1] == "1"
    assert of[ALL] == of[HAND] == chain.options("LFM2.5-8B-A1B", TABLE, "prompts.txt")
    loads = {name: with_build(build, *of[name]) for name, build in BUILDS.items()}
    assert {name for name, load in loads.items() if merged.MERGES in load} == {ONE, ALL}
    assert {name for name, load in loads.items() if "LLAMA_STAGES=1" in load} == {HAND}
    assert {name for name, load in loads.items() if SETTING in load} == {ONE, HAND, ALL}


def test_only_the_merging_differs_between_the_timed_versions() -> None:
    new, old = SPEEDS_OF[ONE], SPEEDS_OF[UNMERGED]
    assert new.libraries == old.libraries and new.programs == old.programs
    assert set(new.settings) - set(old.settings) == {merged.MERGES}


def test_distance() -> None:
    assert merged.distance([3.0, 4.0], [3.0, 4.0]) == 0
    assert merged.distance([3.0, 5.0], [3.0, 4.0]) == 1 / 25
    assert merged.distance([math.nan, 4.0], [3.0, 4.0]) == math.inf
    assert merged.distance([3.0], [3.0, 4.0]) == math.inf
    assert merged.distance([], []) == math.inf


def kind(apart: float = 1e-12, without: float = 1e-11) -> dict[str, Any]:
    return {"stages": 5, "left": 60, "operations": 100, "without": without, "with": without} | {
        "apart": apart
    }


def test_limits_follow_the_error_that_the_gpu_has_anyway() -> None:
    kinds: dict[str, dict[str, Any]] = {
        "F32, seed 1, short": {
            "calm": kind(),
            "touchy": kind(without=1e-7),
            "encoder": None,
            "broken": kind(without=math.inf),  # must not allow any error
        },
        "Q4_K_M, seed 1, long": {"calm": kind(without=1e-3)},
        "full size, short": {"large": kind()},
    }
    limit = merged.limits("Q4_K_M, seed 1, long", kinds)
    assert limit == {"calm": merged.LEAST, "touchy": pytest.approx(1e-6)}
    assert merged.limits("full size, short", kinds) == {"large": merged.FAR}
    # the second run also looks at the tokens one at a time, and takes the larger error
    kinds["F32, seed 1, long"] = {"calm": kind(without=1.0), "touchy": kind(without=1.0)}
    kinds["F32, seed 1, alone"] = {
        "calm": kind(without=1e-6),
        "touchy": kind(without=1e-8),
        "encoder": None,
        "broken": kind(),
    }
    limit = merged.limits("Q4_K_M, seed 1, long", kinds, merged.AGAIN)
    assert limit == {"calm": pytest.approx(1e-5), "touchy": pytest.approx(1e-6)}
    kinds["F32, seed 1, alone"]["calm"] = {"error": "crashed"}
    assert "calm" not in merged.limits("Q4_K_M, seed 1, long", kinds, merged.AGAIN)
    assert merged.expected("Q4_K_M, seed 1, long") == 153
    assert merged.expected("full size, short") == 4
    assert not merged.is_far(kind(apart=1e-11), 1e-10)
    assert merged.is_far(kind(apart=2e-10), 1e-10)
    assert merged.is_far({"error": "crashed"}, 1.0)


def test_merging_may_not_take_the_scores_away_from_the_cpu(
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = kind(without=1e-8) | {"with": 2.9e-8}
    bad = kind(without=1e-8) | {"with": 3.1e-8}
    assert not merged.is_worse(good) and merged.is_worse(bad)
    assert not merged.is_worse(kind(without=1e-13) | {"with": 9e-11})  # below LEAST
    assert merged.is_worse({"error": "crashed"})
    limit = {"good": 1.0, "bad": 1.0}
    assert merged.report_kinds({"good": good, "bad": bad}, limit, 2)
    assert not merged.report_kinds({"good": good, "bad": bad}, limit, 2, against_cpu=True)
    assert "with merged operations: 0; 1 WORSE bad" in capsys.readouterr().out


def test_report_on_known_kinds(capsys: pytest.CaptureFixture[str]) -> None:
    rows = {"a": kind(), "encoder": None, "broken": {"unusable": "no such format"}}
    limit = {"a": 1e-10, "b": 1e-10}
    assert merged.report_kinds(rows, limit, 1)
    text = capsys.readouterr().out
    assert "3 models, 1 of them one token at a time, 1 with merged operations, 0 TOO FAR" in text
    assert "llama.cpp itself does not run: broken" in text
    assert "operations left: 60 of 100; 0.60" in text
    assert not merged.report_kinds(rows | {"b": kind(apart=1.0)}, limit, 2)
    assert "1 TOO FAR b" in capsys.readouterr().out
    assert not merged.report_kinds(rows | {"new": kind()}, limit, 2)  # nothing to compare with
    assert not merged.report_kinds(rows, limit, 2)
    assert "INCOMPLETE" in capsys.readouterr().out


def test_a_model_that_crashes_only_with_merged_operations_counts_as_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def scores_of(
        build: Build, model: Path, layers: int, way: str
    ) -> tuple[list[float], list[int]]:
        if model.stem == "old" or (model.stem == "new" and build == merged.MERGED):
            raise RuntimeError("crashed")
        return ([] if model.stem == "encoder" else [1.0]), [0, 0, 0]

    monkeypatch.setattr(merged, "scores_of", scores_of)
    assert merged.check_kind(Path("encoder.gguf"), "short") is None
    assert merged.check_kind(Path("old.gguf"), "short") == {"unusable": "crashed"}
    assert merged.check_kind(Path("new.gguf"), "short") == {"error": "crashed"}
    found = merged.check_kind(Path("good.gguf"), "short")
    assert found is not None and not merged.is_far(found, merged.LEAST)


def test_report_on_known_times(capsys: pytest.CaptureFixture[str]) -> None:
    times = {PLAIN: 10.0, UNMERGED: 8.0, ONE: 5.0}
    rows = [
        {"version": name, "block": block, "valid": True, "ms": 120 * time, "made": 120}
        for name, time in times.items()
        for block in reversed(range(BLOCKS))
    ]
    assert merged.report_times(rows)
    text = capsys.readouterr().out
    assert "merged / not merged: 1.600 (95% 1.600-1.600) FASTER" in text
    assert "not merged / b13728: 1.250" in text
    assert not merged.report_times(rows[1:])


def test_only_a_version_that_is_surely_fast_enough_replaces_the_other() -> None:
    assert merged.fast_enough(Ratio(0.99, 0.98, 1.0)).startswith("FAST ENOUGH")
    assert merged.fast_enough(Ratio(0.99, 0.97, 1.01)).startswith("UNDECIDED")
    assert merged.fast_enough(Ratio(0.96, 0.95, 0.97)).startswith("TOO SLOW")


def test_the_scores_use_the_criteria_of_the_stages_by_hand() -> None:
    assert set(merged.SCORES) == {stages.AT_ONCE, stages.THEIRS_AT_ONCE, stages.STAGES}
    assert merged.SCORES[stages.STAGES] == (merged.MERGED, "step")
    assert merged.SCORES[stages.AT_ONCE] == (merged.GENERAL, "batch")
