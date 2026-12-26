"""Check a public claim: skipping weight rows in a Metal kernel reduces what DRAM delivers.

mlx-teal-quant-sparse infers this from run time. Here the reads are counted while its unchanged
function runs. The criteria were fixed before the first run; see docs/research.
"""

import json
import random
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    ROOM_BELOW,
    SANDBOX,
    Ratio,
    Run,
    ask,
    counted_over_expected,
    judge,
    load_program,
    measure_round,
    ratio,
    within,
)

LOAD = [
    *("/usr/bin/sandbox-exec", "-p", SANDBOX),
    *("/usr/bin/env", f"PYTHONPATH={ROOT / 'build' / 'teal'}", "PYTHONDONTWRITEBYTECODE=1"),
    *(str(ROOT / "build" / "mlx-env" / "bin" / "python"), str(ROOT / "src" / "skip_load.py")),
]
SKIPPED = (0, 20, 30, 40, 50, 60, 70)
FAKE = (0, 50, 70)
BARE = (0, 50)  # the same kernel without its reads of the scales
VARIANTS = ("t256_sg8", "t256", "t128", "t128_sg8")  # the author's alternatives
KERNELS = [
    *(f"true {p}" for p in SKIPPED),
    *(f"bare {p}" for p in BARE),
    *(f"fake {p}" for p in FAKE),
    *(f"{variant} 50" for variant in VARIANTS),
]
NAMES = [*KERNELS, CONTROL]
RUNS = 12
MAX_ROUNDS = 30
MAX_ERROR = 0.01


def collect() -> tuple[dict[str, list[Run]], float]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {name: [] for name in NAMES}
    with load_program() as control, load_program(LOAD) as load:
        assert load.stdout is not None
        load.stdout.readline()  # printed once the matrices are ready
        worst_error = ask(load, "check 0")["worst_error"]
        programs = {name: control if name == CONTROL else load for name in (*NAMES, *IDLE)}
        for _ in range(MAX_ROUNDS):
            names = [n for n, done in runs.items() if sum(run.valid for run in done) < RUNS]
            if not names:
                break
            for name, run in measure_round(programs, names, rng).items():
                runs[name].append(run)
    return runs, worst_error


def main() -> int:
    environment = describe()
    everything, worst_error = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "skip_check.json"
    report = {
        "environment": environment,
        "worst_error": worst_error,
        "runs": {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in everything.items()},
    }
    out.write_text(json.dumps(report, indent=1) + "\n")

    runs = {name: [run for run in found if run.valid] for name, found in everything.items()}
    dropped = sum(not run.valid for found in everything.values() for run in found)
    print(f"{environment['power']}, low power {environment['low_power_mode']}, {dropped} dropped")
    if any(len(found) < RUNS for found in runs.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1

    idle = statistics.median(statistics.mean(r.idle_bytes_per_s) for r in runs[CONTROL])
    control = counted_over_expected(runs[CONTROL])
    print(f"GPU reads while idle, subtracted: {idle / 1e9:.3f} GB/s")
    print(f"counted/known for our own load: {control}")
    print(f"largest error of the kernel's result: {worst_error:.5f}\n")
    if not within(control) or worst_error > MAX_ERROR:
        print("INVALID: the counters or the kernel cannot be trusted here")
        return 1

    def reach(name: str) -> Ratio:
        return ratio([r.gb_per_s for r in runs[name]], [r.gb_per_s for r in runs[CONTROL]])

    print(f"our own load: {statistics.median(r.gb_per_s for r in runs[CONTROL]):.1f} GB/s")
    print(
        "setting   MB read/sweep  counted/calculated          ms/sweep  counted GB/s  vs own load"
    )
    for name in KERNELS:
        found = runs[name]
        share = counted_over_expected(found)
        megabytes = statistics.median(run.counted_bytes / run.sweeps for run in found) / 1e6
        speed = statistics.median(run.gb_per_s for run in found)
        ms = statistics.median(run.sweep_ms for run in found)
        print(f"{name:9s} {megabytes:10.1f}     {share}   {ms:7.3f}   {speed:7.1f}   {reach(name)}")

    honest = all(within(counted_over_expected(runs[f"true {p}"])) for p in SKIPPED)
    print(f"\nA. reads fall as much as calculated: {'HOLDS' if honest else 'DOES NOT HOLD'}")
    for percent in FAKE[1:]:
        per_byte = {
            p: [r.counted_bytes / r.expected_bytes for r in runs[f"fake {p}"]] for p in (0, percent)
        }
        same = ratio(per_byte[percent], per_byte[0])
        verdict = "HOLDS" if within(same) else "DOES NOT HOLD"
        print(f"B. zeroing {percent}% of the input leaves the reads at {same}: {verdict}")

    time_of = {n: statistics.median(run.sweep_ms for run in runs[n]) for n in KERNELS}
    for percent in SKIPPED:
        gain = time_of["fake 0"] / time_of[f"true {percent}"]
        print(f"speed vs standard MLX at {percent}%: {gain:.2f}x")
    fastest = min(("true 50", *(f"{variant} 50" for variant in VARIANTS)), key=time_of.__getitem__)
    room = {"below": "ROOM", "above": "LITTLE ROOM"}.get(
        judge(reach(fastest), ROOM_BELOW), "UNDECIDED"
    )
    print(f"\nC. fastest at 50% is {fastest}, {reach(fastest)} of our own load: {room}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
