"""Does DRAM open a row for every 256 bytes, however the bytes are ordered?

Then a contiguous read saves a row only if it covers both halves of an aligned block of 256 bytes.
Moving the same reads by 128 bytes makes them split blocks, and the energy they saved comes back
in a predictable amount. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import load_program
from dram_per_token.scatter import LOAD, SHUFFLED, hold
from dram_per_token.units import label

BLOCK = 256
HALF = BLOCK // 2
UNITS = (HALF, 256, 512, 1024, 2048)
ROUNDS = 4
IDLE_W = 0.5  # what the sensor shows without traffic, from the lines of locality.py
CLOSE = 0.15

Power = Mapping[str, float]


def name_of(unit: int, shift: int) -> str:
    return f"moved {shift} {unit} {SHUFFLED}"


def visits(unit: int, shift: int) -> float:
    """How often a block is visited, if every unit is read at another time."""
    if unit < BLOCK:
        return BLOCK / unit
    return 1 if shift == 0 else 1 + BLOCK / unit  # a moved unit reaches into one block more


def energy(power: Mapping[str, Sequence[Power]], unit: int, shift: int) -> float:
    """Picojoules per byte that depend on the traffic."""
    return statistics.median(
        (run["dram_w"] - IDLE_W) / run["gb_per_s"] * 1e3 for run in power[name_of(unit, shift)]
    )


def came_back(power: Mapping[str, Sequence[Power]]) -> dict[int, float]:
    """The energy that the shift adds, relative to what 256 aligned bytes save over 128."""
    saved = energy(power, HALF, 0) - energy(power, BLOCK, 0)
    return {u: (energy(power, u, HALF) - energy(power, u, 0)) / saved for u in UNITS}


def predicted(unit: int) -> float:
    return visits(unit, HALF) - visits(unit, 0)


def fits(power: Mapping[str, Sequence[Power]]) -> bool:
    return all(abs(found - predicted(unit)) < CLOSE for unit, found in came_back(power).items())


def report(power: Mapping[str, Sequence[Power]]) -> None:
    back = came_back(power)
    print(
        "read together   aligned to 256 B          moved by 128 B            came back   predicted"
    )
    for unit in UNITS:
        cells = []
        for shift in (0, HALF):
            found = power[name_of(unit, shift)]
            gb, watts = (statistics.median(r[key] for r in found) for key in ("gb_per_s", "dram_w"))
            cells.append(f"{gb:5.0f} GB/s {watts:5.2f} W")
        print(f"{label(unit):>13s}   {cells[0]}        {cells[1]}   {back[unit]:15.2f}", end="")
        print(f"   {predicted(unit):9.2f}")
    print("ONE ROW PER BLOCK FITS" if fits(power) else "ONE ROW PER BLOCK DOES NOT FIT")
    saved = energy(power, HALF, 0) - energy(power, BLOCK, 0)
    print(f"if so, opening and closing a row costs {saved * BLOCK / 1e3:.1f} nJ")


def main() -> int:
    environment = describe()
    rng = random.Random(0)
    names = [name_of(unit, shift) for unit in UNITS for shift in (0, HALF)]
    power: dict[str, list[dict[str, float]]] = {name: [] for name in names}
    with load_program(LOAD) as load:
        for _ in range(ROUNDS):
            for name in rng.sample(names, len(names)):
                power[name].append(hold(load, [name]))
    out = ROOT / "results" / "blocks.json"
    out.write_text(json.dumps({"environment": environment, "power": power}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(power)
    return 0


if __name__ == "__main__":
    sys.exit(main())
