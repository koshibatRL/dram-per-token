"""Does the DRAM sensor follow real power, or is it computed from the traffic?

Two loads move the same bytes per second, but the sensor puts them 1.4 W apart. If that is real,
the power of the whole computer differs as well. The loads take turns, so that slow changes of the
machine cancel out. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import load_program
from dram_per_token.scatter import LOAD, hold
from dram_per_token.units import name_of

HIGH, LOW = name_of(128), name_of(2048)
PAIRS = 20
DRAWS = 10_000

Pair = Mapping[str, Mapping[str, float]]


def difference(pairs: Sequence[Pair], meter: str) -> tuple[float, float, float]:
    """Mean of HIGH minus LOW within the pairs, with a 95% bootstrap interval."""
    each = [pair[HIGH][meter] - pair[LOW][meter] for pair in pairs]
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(each, k=len(each))) for _ in range(DRAWS))
    return statistics.fmean(each), means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS)]


def verdict(sensor: float, low: float, high: float) -> str:
    if low > sensor / 2:
        return "THE WHOLE COMPUTER SHOWS IT TOO"
    return "THE WHOLE COMPUTER DOES NOT SHOW IT" if high < sensor / 2 else "UNDECIDED"


def report(pairs: Sequence[Pair]) -> None:
    for meter in ("gb_per_s", "dram_w", "whole_w"):
        middle = {
            name: statistics.median(pair[name][meter] for pair in pairs) for name in (HIGH, LOW)
        }
        mean, low, high = difference(pairs, meter)
        print(
            f"{meter:9s} 128 B {middle[HIGH]:7.2f}   2 KB {middle[LOW]:7.2f}   "
            f"difference {mean:+.2f} (95% {low:+.2f} to {high:+.2f})"
        )
    _, low, high = difference(pairs, "whole_w")
    print(verdict(difference(pairs, "dram_w")[0], low, high))


def main() -> int:
    environment = describe()
    rng = random.Random(0)
    pairs: list[dict[str, dict[str, float]]] = []
    with load_program(LOAD) as load:
        for _ in range(PAIRS):
            order = rng.sample((HIGH, LOW), 2)
            pairs.append({name: hold(load, [name]) for name in order})
    out = ROOT / "results" / "sensor.json"
    out.write_text(json.dumps({"environment": environment, "pairs": pairs}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
