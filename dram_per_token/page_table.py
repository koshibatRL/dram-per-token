"""Why do reads that are shuffled over 256 MB or more lose most of the bandwidth?

A guess: the GPU remembers where a limited number of pages are, and has to look up the others.
Two formulas with two numbers each explain experiment 12 equally well. In one, the lookups run
beside the reads and only their number per second is limited. In the other, each adds some time.
This predicts loads that were not measured before with both. It also reads few pages that lie far
apart, to tell the number of pages from the width of the addresses. The criteria were fixed before
the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import CONTROL, IDLE, Ratio, Run, load_program, measure_round, ratio
from dram_per_token.scatter import LOAD, MAX_ROUNDS, MB, PIECE, ROUNDS, RUN_MS, off, speed

PAGE = 1 << 14
NEAR, NEAR_GB = 64 * MB, 187.3  # a range in which all pages are remembered, and its speed
# From results/scatter.json: pages that are remembered, and the cost of the others.
BESIDE_PAGES, LOOKUPS = 8192, 311e6  # per second
ADDED_PAGES, LOOKUP_NS = 10_450, 2.54
CLOSE = 0.10  # to a prediction
KEEPS, LOSES = 0.9, 0.6  # of the speed over NEAR
EVERY = 16  # one page of so many is read: 4,096 pages over 1 GB, as many as in NEAR
FEW_PAGES = f"sparse {EVERY} {1024 * MB}"
OUT = ROOT / "results" / "page_table.json"

Load = tuple[int, int, int]  # the range that is shuffled, bytes in a row, 1/part of every page
NEAREST: Load = (NEAR, PIECE, 1)
AS_MANY: Load = (NEAR, PIECE, EVERY)  # reads 64 MB per pass, like FEW_PAGES
TESTS: tuple[Load, ...] = (
    (512 * MB, 128, 1),
    (512 * MB, 128, 16),
    (512 * MB, 256, 1),
    (1024 * MB, 256, 1),
)
LONGER: tuple[Load, Load] = ((1024 * MB, 1024, 1), (NEAR, 1024, 1))
SHOWN: tuple[Load, ...] = (
    (256 * MB, 128, 1),
    (1024 * MB, 128, 1),
    (256 * MB, 256, 1),
    (1024 * MB, 512, 1),
)


def name_of(load: Load) -> str:
    shuffled_in, unit, part = load
    if unit == PIECE:
        return f"read {PIECE} {shuffled_in} {part} 0"
    return f"units {unit} {shuffled_in} 0"


def forgotten(load: Load, pages: int) -> float:
    """The share of the reads that need a lookup if the GPU remembers so many pages."""
    return max(0.0, 1 - pages / (load[0] / PAGE))


def beside(load: Load) -> float:
    """GB/s if the lookups run beside the reads."""
    share = forgotten(load, BESIDE_PAGES)
    return min(NEAR_GB, LOOKUPS / share * load[1] / 1e9) if share else NEAR_GB


def added(load: Load) -> float:
    """GB/s if every lookup takes some time that the reads wait for."""
    return 1 / (1 / NEAR_GB + forgotten(load, ADDED_PAGES) * LOOKUP_NS / load[1])


FORMULAS: dict[str, Callable[[Load], float]] = {"beside": beside, "added": added}
LOADS = (NEAREST, AS_MANY, *TESTS, *SHOWN, *LONGER)
NAMES = (*map(name_of, LOADS), FEW_PAGES)


def middle(runs: Mapping[str, Sequence[Run]], name: str) -> float:
    return statistics.median(map(speed, runs[name]))


def kept(runs: Mapping[str, Sequence[Run]], name: str, near: Load) -> Ratio:
    return ratio([speed(run) for run in runs[name]], [speed(run) for run in runs[name_of(near)]])


def verdicts(runs: Mapping[str, Sequence[Run]]) -> dict[str, str]:
    fits = [
        name
        for name, formula in FORMULAS.items()
        if all(abs(middle(runs, name_of(load)) / formula(load) - 1) <= CLOSE for load in TESTS)
    ]
    long, few = kept(runs, name_of(LONGER[0]), LONGER[1]), kept(runs, FEW_PAGES, AS_MANY)
    return {
        "the formula that predicts all four new loads": " and ".join(fits) or "neither",
        "1 KB in a row is enough for the full speed": "yes"
        if long.low > KEEPS
        else "no"
        if long.high < KEEPS
        else "undecided",
        "what counts": "the number of pages"
        if few.low > KEEPS
        else "the width of the addresses"
        if few.high < LOSES
        else "undecided",
    }


def report(runs: Mapping[str, Sequence[Run]]) -> None:
    print("shuffled in   in a row   of a page   GB/s   beside   added")
    for load in LOADS:
        mark = "  (test)" if load in TESTS else ""
        print(
            f"{load[0] // MB:8d} MB {load[1]:8d} B {f'1/{load[2]}':>9s}"
            f" {middle(runs, name_of(load)):8.1f} {beside(load):7.1f} {added(load):7.1f}{mark}"
        )
    print(f"one page of {EVERY} over 1 GB: {middle(runs, FEW_PAGES):.1f} GB/s, ", end="")
    print(f"{kept(runs, FEW_PAGES, AS_MANY)} of the speed over 64 MB")
    print(f"1 KB in a row over 1 GB: {kept(runs, name_of(LONGER[0]), LONGER[1])} of the same")
    for question, answer in verdicts(runs).items():
        print(f"{question}: {answer.upper()}")


def collect(names: Sequence[str]) -> dict[str, list[Run]]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {name: [] for name in [*names, CONTROL]}
    with load_program() as own, load_program(LOAD) as load:
        programs = dict.fromkeys([*names, *IDLE], load) | {CONTROL: own}
        for _ in range(MAX_ROUNDS):
            missing = [n for n, found in runs.items() if sum(r.valid for r in found) < ROUNDS]
            if not missing:
                break
            for name, run in measure_round(programs, missing, rng, RUN_MS).items():
                runs[name].append(run)
    return runs


def save(path: Path, environment: Mapping[str, str], runs: Mapping[str, Sequence[Run]]) -> None:
    saved = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
    path.write_text(json.dumps({"environment": environment, "runs": saved}, indent=1) + "\n")


def main() -> int:
    environment = describe()
    runs = collect(NAMES)
    save(OUT, environment, runs)
    valid = {name: [run for run in found if run.valid] for name, found in runs.items()}
    if any(len(found) < ROUNDS for found in valid.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    if wrong := off(valid):
        print("INVALID: " + "; ".join(f"{name} counted {found}" for name, found in wrong.items()))
        return 1
    report(valid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
