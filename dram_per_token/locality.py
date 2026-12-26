"""Do models read their weights row by row, or as if every cache line were somewhere else?

Reading in order and reading shuffled need different amounts of DRAM power for the same traffic;
see scatter.py. This compares real models with both, and asks how much a better order could save.
The criteria were fixed before the run; see docs/specs, also for the first run and its flaw.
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
STREAM = ("sweep 8192 2048 dot pairs each", "sweep 8192 2048 compute pairs each")
LITTLE = 0.03  # of the power of the whole computer

Point = Mapping[str, float]


def fit(points: Sequence[Point]) -> tuple[float, float]:
    """Watts of the DRAM sensor as a straight line over the traffic: at zero, and per GB/s."""
    line = statistics.linear_regression(
        [point["gb_per_s"] for point in points], [point["dram_w"] for point in points]
    )
    return line.intercept, line.slope


def above(point: Point, line: tuple[float, float]) -> float:
    """Watts of the DRAM sensor beyond those of a reference load with the same traffic."""
    at_zero, slope = line
    return point["dram_w"] - at_zero - slope * point["gb_per_s"]


def calibrate(rng: random.Random, points: dict[str, list[dict[str, float]]]) -> None:
    with load_program() as own:
        for name in rng.sample([*STREAM, *STREAM], 2 * len(STREAM)):
            points.setdefault(ORDERED, []).append(hold(own, [name]))
    with load_program(LOAD) as load:
        for name in rng.sample([name_of(SHUFFLED, work=work) for work in WORK], len(WORK)):
            points.setdefault(MIXED, []).append(hold(load, [name]))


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
    lines = {kind: fit(points[kind]) for kind in (ORDERED, MIXED)}
    for kind, line in lines.items():
        worst = max(abs(above(point, line)) for point in points[kind])
        print(
            f"{kind}: {line[0]:.2f} W + {line[1] * 1e3:.1f} pJ per byte, at most {worst:.2f} W off"
        )
    print(
        "load                              GB/s  DRAM sensor  above the line  the shuffled line  of"
    )
    print(
        "                                                      of reads in order   would be   the Mac"
    )
    most = 0.0
    for name, found in points.items():
        if name in lines:
            continue
        gb, watts = (statistics.median(run[key] for run in found) for key in ("gb_per_s", "dram_w"))
        extra = [above(point, lines[ORDERED]) for point in found]
        gap = lines[MIXED][0] - lines[ORDERED][0] + (lines[MIXED][1] - lines[ORDERED][1]) * gb
        shares = [more / point["whole_w"] for more, point in zip(extra, found, strict=True)]
        most = max(most, *shares)
        print(
            f"{name:32s} {gb:5.0f}  {watts:9.2f} W  {' '.join(f'{more:+.2f}' for more in extra)} W"
            f"  {gap:+10.2f} W  {max(shares):7.1%}"
        )
    print(f"a perfect order saves at most {most:.1%} of the power of the whole computer: ", end="")
    print("LITTLE TO GAIN" if most < LITTLE else "WORTH A TRY")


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
