"""Find out why the layers read their weights more slowly than the output matrix does.

Three explanations are tested by changing one thing at a time in a GPU program that reads weights
laid out like llama3.2:1b: the size of each dispatch, the read order, and the arithmetic.
The conditions that rule an explanation out were fixed before the first run; see docs/research.
"""

import json
import random
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from dram_per_token.counters import ROOT, record
from dram_per_token.environment import describe
from dram_per_token.measure import (
    INTERVAL_MS,
    MAX_OTHER_BYTES_PER_S,
    ask,
    judge,
    load_program,
    other_reads,
    ratio,
    wait_until_quiet,
)

RUNS = 8
DECIDING_RUNS = 24
MAX_ROUNDS = 40
COUNTER_TOLERANCE = 0.05

SEEN_IN_INFERENCE = 198.0  # GB/s, reading the output matrix in Ollama
REPRODUCED = 0.95
SAME_AS_TOP = 0.95
SMALL_EFFECT = 0.05

# One "sweep ROWS COLS" reads all the weights in equal matrices. The layers use 512, 2048 and
# 8192 rows of 2048 values (1.1, 4.5 and 17.8 MB) and one matrix of 2048 rows of 8192 values.
CONFIGS = {
    "output matrix, 279 MB": "sweep 128256 2048 dot pairs each",
    "71 MB": "sweep 32768 2048 dot pairs each",
    "17.8 MB": "sweep 8192 2048 dot pairs each",
    "4.5 MB": "sweep 2048 2048 dot pairs each",
    "1.1 MB": "sweep 512 2048 dot pairs each",
    "17.8 MB, no waiting": "sweep 8192 2048 dot pairs none",
    "4.5 MB, no waiting": "sweep 2048 2048 dot pairs none",
    "1.1 MB, no waiting": "sweep 512 2048 dot pairs none",
    "17.8 MB, wide rows": "sweep 2048 8192 dot pairs each",
    "17.8 MB, wide rows, no waiting": "sweep 2048 8192 dot pairs none",
    "279 MB, wide rows": "sweep 32064 8192 dot pairs each",
    "17.8 MB, scattered rows": "sweep 8192 2048 dot scatter each",
    "17.8 MB, whole rows": "sweep 8192 2048 dot whole each",
    "279 MB, scattered rows": "sweep 128256 2048 dot scatter each",
    "17.8 MB, light work": "sweep 8192 2048 light pairs each",
    "17.8 MB, heavy work": "sweep 8192 2048 heavy pairs each",
    "279 MB, light work": "sweep 128256 2048 light pairs each",
    "model, as deployed": "model 1 8192 dot pairs group",
    "model, no small steps": "model 0 8192 dot pairs group",
    "model, no waiting": "model 1 8192 dot pairs none",
    "model, light work": "model 1 8192 light pairs group",
    "model, narrow rows only": "model 1 2048 dot pairs group",
}
TOP = "output matrix, 279 MB"
LAYER = "17.8 MB"
DECIDING = {
    TOP,
    LAYER,
    "17.8 MB, no waiting",
    "17.8 MB, wide rows",
    "17.8 MB, wide rows, no waiting",
    "17.8 MB, light work",
    "model, as deployed",
    "model, no waiting",
}
SWEPT = {512: 1.1, 2048: 4.5, 8192: 17.8, 32768: 71}  # rows: megabytes
WIDTH_BYTES = 2048 // 32 * 34


@dataclass(frozen=True)
class Run:
    gb_per_s: float
    pass_ms: float
    steps: int
    counted_ratio: float
    other_bytes_per_s: float

    @property
    def valid(self) -> bool:
        return (
            self.other_bytes_per_s <= MAX_OTHER_BYTES_PER_S
            and abs(self.counted_ratio - 1) <= COUNTER_TOLERANCE
        )


def fixed_cost_us(speeds: Mapping[float, float]) -> tuple[float, float]:
    """Fit time = bytes / speed + cost per dispatch, from GB/s by dispatch size in bytes."""
    sizes = list(speeds)
    ns_per_byte = [1 / speeds[size] for size in sizes]
    fit = statistics.linear_regression([1 / size for size in sizes], ns_per_byte)
    return fit.slope / 1e3, 1 / fit.intercept


def measure_round(process: "subprocess.Popen[str]", names: Sequence[str]) -> dict[str, Run]:
    wait_until_quiet()
    with record(INTERVAL_MS) as recording:
        answers = {name: ask(process, CONFIGS[name]) for name in names}
    runs = {}
    for name, answer in answers.items():
        t0, t1 = int(answer["t0_ns"]), int(answer["t1_ns"])
        runs[name] = Run(
            gb_per_s=answer["bytes"] / (t1 - t0),
            pass_ms=(t1 - t0) / 1e6 / answer["passes"],
            steps=int(answer["steps"]),
            counted_ratio=recording.log.bytes_between("gpu_rd", t0, t1) / answer["bytes"],
            other_bytes_per_s=other_reads(recording.log, t0, t1),
        )
    return runs


def runs_wanted(name: str) -> int:
    return DECIDING_RUNS if name in DECIDING else RUNS


def collect() -> dict[str, list[Run]]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {name: [] for name in CONFIGS}
    with load_program() as process:
        for _ in range(MAX_ROUNDS):
            # A new random order each round, so that heat and drift do not favour any setting.
            names = [
                n for n, done in runs.items() if sum(run.valid for run in done) < runs_wanted(n)
            ]
            if not names:
                break
            rng.shuffle(names)
            for name, run in measure_round(process, names).items():
                runs[name].append(run)
    return runs


def main() -> int:
    environment = describe()
    everything = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "read_gap.json"
    report = {
        "environment": environment,
        "runs": {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in everything.items()},
    }
    out.write_text(json.dumps(report, indent=1) + "\n")

    speeds = {name: [r.gb_per_s for r in runs if r.valid] for name, runs in everything.items()}
    dropped = sum(not run.valid for runs in everything.values() for run in runs)
    print(f"{environment['power']}, low power {environment['low_power_mode']}, {dropped} dropped")
    if any(len(values) < runs_wanted(name) for name, values in speeds.items()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    print(f"{'setting':30s} GB/s median (min-max)   vs output matrix")
    for name, values in speeds.items():
        print(
            f"{name:30s} {statistics.median(values):7.1f} ({min(values):.1f}-{max(values):.1f})"
            f"   {ratio(values, speeds[TOP])}"
        )

    top = statistics.median(speeds[TOP])
    if top < REPRODUCED * SEEN_IN_INFERENCE:
        print(f"\nNOT REPRODUCED: {top:.1f} GB/s, inference reached {SEEN_IN_INFERENCE}")
    waiting = {WIDTH_BYTES * rows: f"{mb} MB" for rows, mb in SWEPT.items()}
    free = {size: f"{name}, no waiting" for size, name in list(waiting.items())[:3]}
    waiting[WIDTH_BYTES * 128256] = TOP
    for label, names in (("waiting", waiting), ("no waiting", free)):
        cost, limit = fixed_cost_us(
            {size: statistics.median(speeds[n]) for size, n in names.items()}
        )
        print(f"\nfixed cost per dispatch, {label}: {cost:.1f} us (limit {limit:.0f} GB/s)", end="")

    size = ratio(speeds[LAYER], speeds[TOP])
    order = ratio(speeds[f"{LAYER}, wide rows"], speeds[LAYER])
    work = ratio(speeds[f"{LAYER}, light work"], speeds[LAYER])
    print(f"\n\n1 size:  17.8 MB / 279 MB   {size}: {judge(size, SAME_AS_TOP)} {SAME_AS_TOP}")
    print(f"2 order: wide / narrow rows {order}: {judge(order, 1 - SMALL_EFFECT)} 0.95")
    tail = ratio(speeds[f"{LAYER}, wide rows, no waiting"], speeds[f"{LAYER}, no waiting"])
    print(f"  without waiting          {tail}: {judge(tail, 1 - SMALL_EFFECT)} 0.95")
    print(f"3 work:  light / normal     {work}: {judge(work, 1 + SMALL_EFFECT)} 1.05")
    return 0


if __name__ == "__main__":
    sys.exit(main())
