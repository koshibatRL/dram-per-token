"""Why does a loop that reads in order need more DRAM power than a matrix-vector product?

Each of its threads reads 128 bytes, 32 at a time, so neighbouring bytes of one DRAM row are not
asked for at the same moment. This reads the same gigabyte with fewer or more bytes per thread, and
with threads that take turns, so that only who reads together differs.
The criteria were fixed before the run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state
from dram_per_token.environment import describe
from dram_per_token.locality import STREAM, Point, above, fit
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    TOLERANCE,
    Run,
    display_on,
    load_program,
    measure_round,
    ratio,
)
from dram_per_token.scatter import LOAD, RUN_MS, SHUFFLED, hold, off, speed

ALONE = (32, 64, 128, 256, 512, 2048)  # bytes that one thread reads
LINE = 128  # bytes that stay together when shuffled


def in_order(piece: int) -> str:
    return f"read {piece} 0 1 0"


def shuffled(piece: int, unit: int = LINE) -> str:
    return f"pieces {piece} {unit} {SHUFFLED}"


def woven(piece: int, together: int = 32) -> str:
    """As many threads and bytes per thread as in order, but 32 threads take turns."""
    return f"woven {piece} {together}"


NAMES = (
    *map(in_order, ALONE),
    *(shuffled(32), shuffled(LINE), shuffled(32, 2 * LINE)),
    *(woven(LINE), woven(512), woven(512, 512)),  # the last one reads as in order
)
POWER_ROUNDS = 5
SPEED_ROUNDS = 12
MAX_ROUNDS = 30
NOTHING = 0.2  # W
MUCH = 1.0  # W
MOST = 0.8  # of what shuffling costs
FASTER = 1.01


def measure_power(rng: random.Random) -> list[dict[str, dict[str, float]]]:
    rounds = []
    with load_program() as matrix, load_program(LOAD) as loop:
        for _ in range(POWER_ROUNDS):
            names = [*STREAM, *NAMES]
            rounds.append(
                {
                    name: hold(matrix if name in STREAM else loop, [name])
                    for name in rng.sample(names, len(names))
                }
            )
    return rounds


def measure_speed(rng: random.Random) -> dict[str, list[Run]]:
    runs: dict[str, list[Run]] = {name: [] for name in [*NAMES, CONTROL]}
    with load_program() as own, load_program(LOAD) as load:
        programs = dict.fromkeys([*NAMES, *IDLE], load) | {CONTROL: own}
        for _ in range(MAX_ROUNDS):
            missing = [n for n, found in runs.items() if sum(r.valid for r in found) < SPEED_ROUNDS]
            if not missing:
                break
            for name, run in measure_round(programs, missing, rng, RUN_MS).items():
                runs[name].append(run)
    return runs


def extra(one: Mapping[str, Point]) -> dict[str, float]:
    """Watts above the matrix-vector product of the same round, at the same GB/s."""
    line = fit([one[name] for name in STREAM])
    return {name: above(one[name], line) for name in NAMES}


def verdicts(rounds: Sequence[Mapping[str, float]]) -> dict[str, bool]:
    """Each has to hold in every round."""
    small, line = in_order(32), in_order(LINE)
    return {
        "THE EXTRA POWER IN ORDER IS GONE WITH 32 BYTES PER THREAD": all(
            one[small] <= NOTHING and one[line] - one[small] >= NOTHING for one in rounds
        ),
        "THE SAME SHUFFLED LINES NEED LESS WHEN FOUR THREADS READ THEM TOGETHER": all(
            one[shuffled(LINE)] - one[shuffled(32)] >= MUCH for one in rounds
        ),
        "512 BYTES PER THREAD IN ORDER COST ABOUT AS MUCH AS SHUFFLING": all(
            one[in_order(512)] >= MOST * one[shuffled(LINE)] for one in rounds
        ),
        "WITH 512 BYTES, AS MANY THREADS NEED LESS WHEN NEIGHBOURS ARE READ TOGETHER": all(
            one[woven(512, 512)] - one[woven(512)] >= MUCH for one in rounds
        ),
        "WITH 128 BYTES, THE EXTRA POWER IS GONE WHEN NEIGHBOURS ARE READ TOGETHER": all(
            one[woven(LINE)] <= NOTHING for one in rounds
        ),
        "256 BYTES PER THREAD COST ABOUT AS MUCH AS 512": all(
            one[in_order(256)] >= MOST * one[in_order(512)] for one in rounds
        ),
        "SHUFFLED BLOCKS OF 256 BYTES COST AT MOST 0.2 W WHEN EIGHT THREADS SHARE ONE": all(
            one[shuffled(32, 2 * LINE)] <= NOTHING for one in rounds
        ),
        "HALVES OF SUCH A BLOCK AT DIFFERENT TIMES COST LESS THAN 1 W": all(
            one[shuffled(32)] - one[shuffled(32, 2 * LINE)] < MUCH for one in rounds
        ),
    }


def unsteady(power: Sequence[Mapping[str, Point]]) -> list[str]:
    """Loads whose traffic in some round was too far off its median."""
    found = []
    for name in (*STREAM, *NAMES):
        rates = [one[name]["gb_per_s"] for one in power]
        middle = statistics.median(rates)
        if any(abs(rate / middle - 1) > TOLERANCE for rate in rates):
            found.append(name)
    return found


def report(power: Sequence[Mapping[str, Point]], runs: Mapping[str, Sequence[Run]]) -> None:
    rounds = [extra(one) for one in power]
    print(
        "load                          GB/s  DRAM sensor  computer  above the matrix-vector product"
    )
    for name in NAMES:
        gb = statistics.median(speed(run) for run in runs[name])
        watts, whole = (
            statistics.median(one[name][key] for one in power) for key in ("dram_w", "whole_w")
        )
        more = [one[name] for one in rounds]
        print(
            f"{name:27s} {gb:6.1f}  {watts:9.2f} W  {whole:6.1f} W  "
            f"{statistics.median(more):+.2f} W ({min(more):+.2f} to {max(more):+.2f})"
        )
    for claim, holds in verdicts(rounds).items():
        print(claim if holds else f"NOT CONFIRMED: {claim}")
    fewer, line = ([speed(run) for run in runs[in_order(piece)]] for piece in (32, LINE))
    gain = ratio(fewer, line)
    print(f"32 bytes per thread against {LINE}, speed: {gain}: ", end="")
    print("FASTER" if gain.low > FASTER else "NOT CLEARLY FASTER")


def main() -> int:
    rng = random.Random(39)
    with display_on():
        check_state()
        environment = describe()
        power = measure_power(rng)
        runs = measure_speed(rng)
    saved = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
    out = ROOT / "results" / "neighbours.json"
    out.write_text(
        json.dumps({"environment": environment, "power": power, "runs": saved}, indent=1) + "\n"
    )
    valid = {name: [run for run in found if run.valid] for name, found in runs.items()}
    if any(len(found) < SPEED_ROUNDS for found in valid.values()):
        print("INVALID: too few quiet runs; try again when the machine is idle")
        return 1
    wrong = [f"{name} counted {found}" for name, found in off(valid).items()]
    wrong += [f"{name} was not steady while the power was read" for name in unsteady(power)]
    if wrong:
        print("INVALID: " + "; ".join(wrong))
        return 1
    report(power, valid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
