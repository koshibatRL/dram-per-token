"""How much memory does one entry stand for where the GPU remembers pages?

Experiment 31 showed that reads over 1 GB stay slow when only one page of 16 is read, so the GPU
does not remember single pages. A guess: it remembers units of 128 KB. Then it does not matter
whether one or all of the 8 pages of a unit are read, and with one page of 32 half of the units
are remembered. The criteria were fixed before the first run; see docs/specs.
"""

import sys
from collections.abc import Mapping, Sequence

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import Run
from dram_per_token.page_table import (
    BESIDE_PAGES,
    LOOKUPS,
    NEAR,
    NEAR_GB,
    PAGE,
    collect,
    middle,
    save,
)
from dram_per_token.scatter import MB, PIECE, ROUNDS, off

RANGE = 1024 * MB
EVERY = (2, 4, 8, 32)  # one page of so many is read
FEWEST = 32  # 32 MB per pass, so the cache of the chip can serve a part
SEEN = (1, 16)  # measured before: all pages, and one of 16
UNITS = (1, 2, 4, 8, 16, 32)  # pages
CLOSE = 0.10  # to a prediction
SAME = 0.03  # as all pages, while one page of every unit is read
OUT = ROOT / "results" / "page_units.json"


def name_of(every: int, shuffled_in: int = RANGE) -> str:
    return f"sparse {every} {shuffled_in}"


CLOSE_TOGETHER = name_of(FEWEST, NEAR)  # the same pages, but shuffled over 64 MB at a time


def predicted(every: int, unit: int) -> float:
    """GB/s if units of so many pages are remembered, 128 MB in all, and lookups set the pace."""
    touched = RANGE // PAGE // max(every, unit)
    remembered = min(1.0, BESIDE_PAGES / unit / touched)
    if remembered == 1:
        return NEAR_GB
    return min(NEAR_GB, LOOKUPS / (1 - remembered) * PIECE / 1e9)


def fitting(speeds: Mapping[int, float]) -> list[int]:
    """The units, in pages, that fit every load; `speeds` also has the one that reads all pages."""
    return [
        unit
        for unit in UNITS
        if all(abs(speeds[every] / predicted(every, unit) - 1) <= CLOSE for every in EVERY)
        and all(abs(speeds[every] / speeds[1] - 1) <= SAME for every in EVERY if every <= unit)
    ]


def size(unit: int) -> str:
    words = f"{unit * PAGE >> 10} KB"
    return f"{words} or more, or the range alone" if unit == UNITS[-1] else words


def report(runs: Mapping[str, Sequence[Run]]) -> None:
    speeds = {every: middle(runs, name_of(every)) for every in (1, *EVERY)}
    print("one page of   GB/s   " + " ".join(f"{unit * PAGE >> 10:4d} KB" for unit in UNITS))
    for every, found in speeds.items():
        print(f"{every:11d} {found:6.1f}   ", end="")
        print(" ".join(f"{predicted(every, unit):7.1f}" for unit in UNITS))
    print(f"the same pages as the last, 64 MB at a time: {middle(runs, CLOSE_TOGETHER):.1f} GB/s")
    fits = " or ".join(map(size, fitting(speeds)))
    print("the unit that fits all four loads:", fits or "NONE")


def main() -> int:
    environment = describe()
    few = {name_of(FEWEST), CLOSE_TOGETHER}
    runs = collect([*map(name_of, (1, *EVERY)), CLOSE_TOGETHER])
    save(OUT, environment, runs)
    valid = {name: [run for run in found if run.valid] for name, found in runs.items()}
    if any(len(found) < ROUNDS for found in valid.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    wrong = off(valid)
    for name in few & wrong.keys():
        print(f"{name}: DRAM counted {wrong[name]} of the bytes; a part came from the cache")
    if others := {name: found for name, found in wrong.items() if name not in few}:
        print("INVALID: " + "; ".join(f"{name} counted {found}" for name, found in others.items()))
        return 1
    report(valid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
