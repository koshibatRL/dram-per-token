import json
import statistics
from collections.abc import Callable

import pytest

from dram_per_token.counters import ROOT
from dram_per_token.measure import Run
from dram_per_token.page_table import (
    BESIDE_PAGES,
    FEW_PAGES,
    LOADS,
    LOOKUPS,
    NEAREST,
    SHOWN,
    TESTS,
    Load,
    added,
    beside,
    forgotten,
    name_of,
    verdicts,
)
from dram_per_token.scatter import MB, PIECE


def runs_like(formula: Callable[[Load], float], few_pages: float) -> dict[str, list[Run]]:
    rates = {name_of(load): formula(load) for load in LOADS} | {FEW_PAGES: few_pages}
    return {
        name: [Run(rate * 1e9, rate * 1e9, 1.0, 1, 0, 0.0, (0.0,))] * 8
        for name, rate in rates.items()
    }


def test_the_numbers_come_from_the_saved_run() -> None:
    saved = json.loads((ROOT / "results" / "scatter.json").read_text())["runs"]
    lookups = []
    for load in ((r * MB, PIECE, part) for r in (256, 1024) for part in (1, 16)):
        found = [run["expected_bytes"] / run["seconds"] for run in saved[name_of(load)]]
        rate = statistics.median(found)
        assert beside(load) == pytest.approx(rate / 1e9, rel=0.04)
        assert added(load) == pytest.approx(rate / 1e9, rel=0.04)
        lookups.append(rate / PIECE * forgotten(load, BESIDE_PAGES))
    assert statistics.fmean(lookups) == pytest.approx(LOOKUPS, rel=0.005)


def test_nothing_is_looked_up_in_a_small_range() -> None:
    assert forgotten(NEAREST, BESIDE_PAGES) == 0
    assert beside(NEAREST) == pytest.approx(added(NEAREST))


def test_the_loads_can_tell_the_formulas_apart() -> None:
    names = list(verdicts(runs_like(beside, 185.0)).values())
    assert names == ["beside", "yes", "the number of pages"]
    names = list(verdicts(runs_like(added, 45.0)).values())
    assert names == ["added", "no", "the width of the addresses"]
    names = list(verdicts(runs_like(lambda load: 100.0, 70.0)).values())
    assert names == ["neither", "yes", "undecided"]


def test_the_new_loads_are_not_those_that_gave_the_numbers() -> None:
    assert not set(TESTS) & {*SHOWN, NEAREST}
