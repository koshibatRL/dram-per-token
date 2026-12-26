"""Do models read their weights row by row, or as if every cache line were somewhere else?

Reading in order and reading shuffled need different amounts of DRAM power for the same traffic;
see scatter.py. This places real models between the two. The criteria were fixed before the first
run; see docs/specs.
"""

import json
import random
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.limits import ENVIRONMENT
from dram_per_token.measure import load_program
from dram_per_token.moe import PROMPTS, SETUPS
from dram_per_token.moe import command as moe_command
from dram_per_token.scatter import LOAD, SHUFFLED, hold, name_of
from dram_per_token.speculative import command as dense_command

WORK = (0, 100, 160, 320)  # arithmetic that brings the traffic down to about 40 GB/s
ORDERED, MIXED = "in order", "shuffled"
DENSE = ("verify 1", "verify 5")  # tokens in one pass
MOE = {
    "LFM2.5-8B-A1B": (0, 3),  # drafts per check
    "MiniCPM5-15B-A2.5B": (0,),
}
ROUNDS = 3
NEAR = 0.25

Point = Mapping[str, float]


def fit(points: Sequence[Point]) -> tuple[float, float]:
    """Watts of the DRAM sensor as a straight line over the traffic: at zero, and per GB/s."""
    line = statistics.linear_regression(
        [point["gb_per_s"] for point in points], [point["dram_w"] for point in points]
    )
    return line.intercept, line.slope


def shuffledness(point: Point, ordered: Sequence[Point], mixed: Sequence[Point]) -> float:
    """0: as much power as reading in order at the same traffic. 1: as much as shuffled reads."""
    low, high = (a + b * point["gb_per_s"] for a, b in (fit(ordered), fit(mixed)))
    return (point["dram_w"] - low) / (high - low)


def verdict(found: Sequence[float]) -> str:
    if max(found) < NEAR:
        return "NEARLY IN ORDER"
    return "NEARLY SHUFFLED" if min(found) > 1 - NEAR else "IN BETWEEN"


def calibrate(rng: random.Random, points: dict[str, list[dict[str, float]]]) -> None:
    names = {
        name_of(shuffled_in, work=work): kind
        for kind, shuffled_in in ((ORDERED, 0), (MIXED, SHUFFLED))
        for work in WORK
    }
    with load_program(LOAD) as load:
        for name in rng.sample(list(names), len(names)):
            points.setdefault(names[name], []).append(hold(load, [name]))


def collect(rng: random.Random) -> dict[str, list[dict[str, float]]]:
    points: dict[str, list[dict[str, float]]] = {}

    def repeat(load: "subprocess.Popen[str]", loads: Mapping[str, Sequence[str]]) -> None:
        assert load.stdout is not None
        if not load.stdout.readline():
            raise RuntimeError(f"no program to run {', '.join(loads)}")
        for _ in range(ROUNDS):
            for name in rng.sample(list(loads), len(loads)):
                points.setdefault(name, []).append(hold(load, loads[name]))

    calibrate(rng, points)
    for bits in (8, 4):
        with load_program(dense_command(ENVIRONMENT, bits)) as model:
            repeat(model, {f"Qwen2.5-3B, {bits} bits, {name}": [name] for name in DENSE})
    for setup, numbers in MOE.items():
        for drafts in numbers:
            answers = [f"answer {prompt}" for prompt in rng.sample(range(PROMPTS), PROMPTS)]
            with load_program(moe_command(SETUPS[setup], drafts)) as model:
                repeat(model, {f"{setup}, {drafts} drafts": answers})
    calibrate(rng, points)  # again, to see whether anything drifted
    return points


def report(points: Mapping[str, Sequence[Point]]) -> None:
    ordered, mixed = points[ORDERED], points[MIXED]
    for kind, found in ((ORDERED, ordered), (MIXED, mixed)):
        at_zero, slope = fit(found)
        worst = max(abs(p["dram_w"] - at_zero - slope * p["gb_per_s"]) for p in found)
        print(f"{kind}: {at_zero:.2f} W + {slope * 1e3:.1f} pJ per byte, at most {worst:.2f} W off")
    print("load                              GB/s  of it written  DRAM sensor  0 in order, 1 mixed")
    for name, found in points.items():
        if name in (ORDERED, MIXED):
            continue
        places = [shuffledness(point, ordered, mixed) for point in found]
        gb, written, watts = (
            statistics.median(point[key] for point in found)
            for key in ("gb_per_s", "written_gb_per_s", "dram_w")
        )
        print(
            f"{name:32s} {gb:5.0f}  {written:13.1f}  {watts:9.2f} W  "
            f"{' '.join(f'{place:.2f}' for place in places)}: {verdict(places)}"
        )


def main() -> int:
    environment = describe()
    points = collect(random.Random(0))
    out = ROOT / "results" / "locality.json"
    out.write_text(json.dumps({"environment": environment, "points": points}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(points)
    return 0


if __name__ == "__main__":
    sys.exit(main())
