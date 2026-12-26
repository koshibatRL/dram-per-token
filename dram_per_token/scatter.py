"""What does it cost to open DRAM rows, and does the way models read their weights pay that price?

DRAM reads from an open row. Reading somewhere else means closing it and opening another one, which
takes time and energy. A Mac does not count these openings, so this compares reads of the same
bytes in order and shuffled: their speed, and the power of a sensor that follows the DRAM traffic.
The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from itertools import cycle

from dram_per_token.counters import ROOT, record
from dram_per_token.energy import MEMORY, SETTLE_NS, WHOLE, watch_power
from dram_per_token.environment import describe
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    Ratio,
    Run,
    ask,
    counted_over_expected,
    load_program,
    measure_round,
    ratio,
    wait_until_quiet,
    within,
)

LOAD = [str(ROOT / "build" / "scatter")]
PIECE = 128  # bytes, a cache line
MB = 1 << 20
RANGES = (0, 1 << 14, MB, 16 * MB, 64 * MB, 128 * MB, 256 * MB, 1024 * MB)
PARTS = (1, 16)  # all of every page, and only a sixteenth of it
ROUNDS = 8
MAX_ROUNDS = 24
RUN_MS = 40
SHUFFLED = 64 * MB  # far more rows than there are banks, and still few enough pages
HIDDEN = 0.9  # of the speed in order
FALLEN = 0.6
POWER_RANGES = (0, 1 << 14, MB, 16 * MB, SHUFFLED)
POWER_ROUNDS = 4
POWER_NS = 6_000_000_000
EXTRA = 1.1  # energy per byte, against reading in order

Power = Mapping[str, float]


def name_of(shuffled_in: int, part: int = 1, work: int = 0) -> str:
    return f"read {PIECE} {shuffled_in} {part} {work}"


def label(shuffled_in: int) -> str:
    if shuffled_in == 0:
        return "in order"
    return f"{shuffled_in // MB} MB" if shuffled_in >= MB else f"{shuffled_in >> 10} KB"


def speed(run: Run) -> float:
    return run.expected_bytes / run.seconds / 1e9


def measure_speed(rng: random.Random) -> dict[str, list[Run]]:
    names = [name_of(r, part) for part in PARTS for r in RANGES if part == 1 or r == 0 or r >= MB]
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


def hold(load: "subprocess.Popen[str]", names: Sequence[str]) -> dict[str, float]:
    """Repeat loads for some seconds; mean traffic and power once the sensors have settled."""
    wait_until_quiet()
    time.sleep(1)
    with record(20) as recording, watch_power() as rows:
        time.sleep(0.1)
        start = time.monotonic_ns()
        turns = cycle(names)
        while time.monotonic_ns() - start < POWER_NS:
            ask(load, next(turns), 480)
        end = time.monotonic_ns()
        time.sleep(0.1)
    window = [(start + SETTLE_NS, end)]
    kept = [row for row in rows if window[0][0] <= row["t_ns"] <= end]
    moved = recording.log.rate("total_rd", window) + recording.log.rate("total_wr", window)
    return {
        "gb_per_s": moved / 1e9,
        "written_gb_per_s": recording.log.rate("total_wr", window) / 1e9,
        "dram_w": statistics.mean(row[MEMORY] for row in kept),
        "whole_w": statistics.mean(row[WHOLE] for row in kept),
    }


def measure_power(rng: random.Random) -> dict[str, list[dict[str, float]]]:
    names = [name_of(shuffled_in) for shuffled_in in POWER_RANGES]
    found: dict[str, list[dict[str, float]]] = {name: [] for name in names}
    with load_program(LOAD) as load:
        for _ in range(POWER_ROUNDS):
            for name in rng.sample(names, len(names)):
                found[name].append(hold(load, [name]))
    return found


def falls_at(runs: Mapping[str, Sequence[Run]], part: int) -> int:
    """The smallest range in which shuffled reads get clearly slower than reads in order."""
    base = [speed(run) for run in runs[name_of(0, part)]]
    for shuffled_in in RANGES:
        found = runs.get(name_of(shuffled_in, part))
        if found and ratio([speed(run) for run in found], base).high < FALLEN:
            return shuffled_in
    return 0


def picojoules(run: Power) -> float:
    return run["dram_w"] / run["gb_per_s"] * 1e3


def report(runs: Mapping[str, Sequence[Run]], power: Mapping[str, Sequence[Power]]) -> None:
    print("shuffled in     GB/s, all of every page     GB/s, a sixteenth of it")
    for shuffled_in in RANGES:
        cells = [
            f"{statistics.median(speed(run) for run in runs[name]):27.1f}" if name in runs else ""
            for name in (name_of(shuffled_in, part) for part in PARTS)
        ]
        print(f"{label(shuffled_in):>11s}" + "".join(cells))
    base = [speed(run) for run in runs[name_of(0)]]
    kept = ratio([speed(run) for run in runs[name_of(SHUFFLED)]], base)
    print(f"speed when shuffled in {label(SHUFFLED)}: {kept} of the speed in order")
    print("OPENING ROWS IS HIDDEN" if kept.low > HIDDEN else "OPENING ROWS COSTS SPEED")
    whole, sparse = falls_at(runs, 1), falls_at(runs, 16)
    print(
        f"the speed falls at {label(whole)}, and at {label(sparse)} with 1/16 of the bytes: ",
        end="",
    )
    print("THE NUMBER OF PAGES DECIDES" if whole == sparse > 0 else "NOT EXPLAINED BY PAGES")

    print("\nshuffled in    GB/s   DRAM sensor   pJ per byte   whole computer")
    for shuffled_in in POWER_RANGES:
        found = power[name_of(shuffled_in)]
        gb, dram, whole_w = (
            statistics.median(run[key] for run in found)
            for key in ("gb_per_s", "dram_w", "whole_w")
        )
        joules = statistics.median(map(picojoules, found))
        print(
            f"{label(shuffled_in):>11s}  {gb:6.1f}  {dram:10.2f} W  {joules:12.1f}"
            f"  {whole_w:12.1f} W"
        )
    shuffled, ordered = (
        [picojoules(run) for run in power[name_of(shuffled_in)]] for shuffled_in in (SHUFFLED, 0)
    )
    more = ratio(shuffled, ordered)
    print(f"energy per byte when shuffled in {label(SHUFFLED)}: {more} of that in order")
    print("OPENING ROWS COSTS ENERGY" if more.low > EXTRA else "NO CLEAR EXTRA ENERGY")


def off(runs: Mapping[str, Sequence[Run]]) -> dict[str, Ratio]:
    """Loads whose counted bytes are not the bytes they read."""
    counted = {name: counted_over_expected(found) for name, found in runs.items()}
    return {name: found for name, found in counted.items() if not within(found)}


def main() -> int:
    environment = describe()
    rng = random.Random(0)
    runs = measure_speed(rng)
    power = measure_power(rng)
    saved = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
    out = ROOT / "results" / "scatter.json"
    out.write_text(
        json.dumps({"environment": environment, "runs": saved, "power": power}, indent=1) + "\n"
    )
    print(f"{environment['power']}, display {environment['display']}")
    valid = {name: [run for run in found if run.valid] for name, found in runs.items()}
    if any(len(found) < ROUNDS for found in valid.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    report(valid, power)
    if wrong := off(valid):
        print("INVALID: " + "; ".join(f"{name} counted {found}" for name, found in wrong.items()))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
