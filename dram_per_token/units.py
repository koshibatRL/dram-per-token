"""How many bytes have to follow each other before shuffling them costs no extra DRAM energy?

If the extra energy of shuffled reads is the price of opening rows, twice as many bytes per visit
halve it, until whole rows are read. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import load_program
from dram_per_token.scatter import LOAD, MB, SHUFFLED, hold, picojoules

UNITS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536, MB)
ROUNDS = 4
HALVED = (0.4, 0.6)  # what a doubling may leave of the extra energy
CHEAP = 0.1  # of the energy per byte with the largest units

Power = Mapping[str, float]


def name_of(unit: int) -> str:
    return f"units {unit} {SHUFFLED} 0"


def label(unit: int) -> str:
    return f"{unit} B" if unit < 1024 else f"{unit // 1024} KB" if unit < MB else f"{unit // MB} MB"


def extra(power: Mapping[str, Sequence[Power]]) -> dict[int, float]:
    """Picojoules per byte on top of what the largest units need."""
    each = {unit: statistics.median(map(picojoules, power[name_of(unit)])) for unit in UNITS}
    return {unit: value - each[UNITS[-1]] for unit, value in each.items()}


def halves(more: Mapping[int, float]) -> bool:
    """Whether each of the first three doublings leaves about half of the extra energy."""
    left = [more[after] / more[before] for before, after in zip(UNITS[:3], UNITS[1:4], strict=True)]
    return all(HALVED[0] <= part <= HALVED[1] for part in left)


def enough(power: Mapping[str, Sequence[Power]]) -> int:
    """The smallest unit from which on the extra energy stays below a tenth."""
    base = statistics.median(map(picojoules, power[name_of(UNITS[-1])]))
    more = extra(power)
    return next(
        unit
        for i, unit in enumerate(UNITS)
        if all(more[larger] < CHEAP * base for larger in UNITS[i:])
    )


def report(power: Mapping[str, Sequence[Power]]) -> None:
    more = extra(power)
    print("bytes in a row    GB/s   DRAM sensor   pJ per byte   on top of 1 MB   left by doubling")
    for i, unit in enumerate(UNITS):
        found = power[name_of(unit)]
        gb, watts = (statistics.median(run[key] for run in found) for key in ("gb_per_s", "dram_w"))
        each = sorted(map(picojoules, found))
        left = f"{more[unit] / more[UNITS[i - 1]]:16.2f}" if 0 < i < 4 else ""
        print(
            f"{label(unit):>14s}  {gb:6.1f}  {watts:10.2f} W  {each[0]:5.1f} to {each[-1]:4.1f}"
            f"  {more[unit]:15.1f}  {left}"
        )
    print("FITS OPENING ROWS" if halves(more) else "DOES NOT FIT OPENING ROWS")
    print(f"less than a tenth extra from {label(enough(power))} on")


def main() -> int:
    environment = describe()
    rng = random.Random(0)
    power: dict[str, list[dict[str, float]]] = {name_of(unit): [] for unit in UNITS}
    with load_program(LOAD) as load:
        for _ in range(ROUNDS):
            for name in rng.sample(list(power), len(power)):
                power[name].append(hold(load, [name]))
    out = ROOT / "results" / "units.json"
    out.write_text(json.dumps({"environment": environment, "power": power}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(power)
    return 0


if __name__ == "__main__":
    sys.exit(main())
