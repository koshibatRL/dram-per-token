"""Check why verifying drafts is not free: does the large model read its weights more than once?

One pass of the large model over k + 1 tokens is compared with one pass over a single token, in
bytes read from DRAM and in time. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    ROOM_BELOW,
    SANDBOX,
    TOLERANCE,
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

LARGE = ROOT / "build" / "models" / "Qwen2.5-3B-Instruct-8bit"
SMALL = ROOT / "build" / "models" / "Qwen2.5-0.5B-Instruct-4bit"
PAPER, CURRENT = "MLX 0.31.1", "MLX 0.32.5"  # the newest when the paper's code appeared, and later
FOUR_BITS = f"{PAPER}, 4 bits"  # half the bytes for the same arithmetic
SETUPS = {
    PAPER: ("mlx-lm-paper-env", 8),
    CURRENT: ("mlx-lm-env", 8),
    FOUR_BITS: ("mlx-lm-paper-env", 4),
}
ORDER = (PAPER, FOUR_BITS, CURRENT, CURRENT, FOUR_BITS, PAPER)  # drift favours none of them
ONE, DECIDING = "verify 1", "verify 5"  # k = 4
VERIFY = (ONE, "verify 2", "verify 3", DECIDING, "verify 7")
PLAIN, DRAFT = "plain 4", "draft 4"
NAMES = [*VERIFY, PLAIN, DRAFT, CONTROL]
FOUR_BIT_NAMES = [ONE, DECIDING, CONTROL]
RUN_MS = 200
RUNS_PER_BLOCK = 6
MAX_ROUNDS = 40
MAX_ERROR = 0.01
SAME_TIME = 1.10

Runs = Mapping[str, Sequence[Run]]


def command(environment: str, bits: int) -> list[str]:
    return [
        *("/usr/bin/sandbox-exec", "-p", SANDBOX),
        *("/usr/bin/env", "HF_HUB_OFFLINE=1", "PYTHONDONTWRITEBYTECODE=1"),
        *(str(ROOT / "build" / environment / "bin" / "python"),),
        *(str(ROOT / "src" / "speculative_load.py"), str(LARGE), str(SMALL), str(bits)),
    ]


def reads(runs: Runs, name: str) -> Ratio:
    """Bytes counted for one pass, relative to a pass over one token."""
    per_pass = {n: [r.counted_bytes / r.sweeps for r in runs[n]] for n in (name, ONE)}
    return ratio(per_pass[name], per_pass[ONE])


def times(runs: Runs, name: str) -> Ratio:
    return ratio([r.sweep_ms for r in runs[name]], [r.sweep_ms for r in runs[ONE]])


def judge_reads(found: Ratio) -> str:
    if within(found):
        return "ONE READ"
    return "MORE READS" if judge(found, 1 + TOLERANCE) == "above" else "UNDECIDED"


def judge_time(found: Ratio) -> str:
    return {"below": "ABOUT THE SAME", "above": "LONGER"}.get(judge(found, SAME_TIME), "UNDECIDED")


def settings(setup: str) -> list[str]:
    return FOUR_BIT_NAMES if setup == FOUR_BITS else NAMES


def measure_block(setup: str, rng: random.Random) -> tuple[dict[str, list[Run]], float]:
    runs: dict[str, list[Run]] = {name: [] for name in settings(setup)}
    with load_program() as control, load_program(command(*SETUPS[setup])) as model:
        assert model.stdout is not None
        model.stdout.readline()  # printed once both models are ready
        worst_error = ask(model, "check 0")["worst_error"]
        programs = {name: control if name == CONTROL else model for name in (*runs, *IDLE)}
        for _ in range(MAX_ROUNDS):
            names = [n for n, rs in runs.items() if sum(r.valid for r in rs) < RUNS_PER_BLOCK]
            if not names:
                break
            for name, run in measure_round(programs, names, rng, RUN_MS).items():
                runs[name].append(run)
    return runs, worst_error


def collect() -> tuple[dict[str, dict[str, list[Run]]], float]:
    rng = random.Random(0)
    everything: dict[str, dict[str, list[Run]]] = {s: {n: [] for n in settings(s)} for s in SETUPS}
    worst = 0.0
    for setup in ORDER:
        runs, error = measure_block(setup, rng)
        worst = max(worst, error)
        for name, found in runs.items():
            everything[setup][name] += found
    return everything, worst


def report(setup: str, runs: Runs) -> None:
    def reach(name: str) -> Ratio:
        return ratio([r.gb_per_s for r in runs[name]], [r.gb_per_s for r in runs[CONTROL]])

    own = statistics.median(r.gb_per_s for r in runs[CONTROL])
    print(f"\n== {setup}; our own load reads {own:.1f} GB/s")
    print("pass       GB read  counted/calculated          vs one token                ms    ")
    for name in settings(setup)[:-1]:
        found = runs[name]
        gigabytes = statistics.median(r.counted_bytes / r.sweeps for r in found) / 1e9
        ms = statistics.median(r.sweep_ms for r in found)
        print(f"{name:9s} {gigabytes:8.3f}  {counted_over_expected(found)}", end="   ")
        if name in VERIFY:
            print(f"{reads(runs, name)}  {ms:6.2f}  time {times(runs, name)}", end="")
        else:
            print(f"{'':25s}  {ms:6.2f}", end="")
        print(f"  {statistics.median(r.gb_per_s for r in found):6.1f} GB/s")
    amount, duration = reads(runs, DECIDING), times(runs, DECIDING)
    print(f"5 tokens at once: {judge_reads(amount)}, {judge_time(duration)}")
    if DRAFT not in runs:
        return
    limited = {"below": "NO", "above": "NOT RULED OUT"}.get(
        judge(reach(DRAFT), ROOM_BELOW), "UNDECIDED"
    )
    print(f"small model limited by bandwidth: {limited}; {reach(DRAFT)} of our own load")


def main() -> int:
    environment = describe()
    everything, worst_error = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "speculative.json"
    saved = {
        setup: {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
        for setup, runs in everything.items()
    }
    results = {"environment": environment, "worst_error": worst_error, "runs": saved}
    out.write_text(json.dumps(results, indent=1) + "\n")

    valid = {
        setup: {n: [r for r in rs if r.valid] for n, rs in runs.items()}
        for setup, runs in everything.items()
    }
    dropped = sum(not r.valid for v in everything.values() for rs in v.values() for r in rs)
    print(f"{environment['power']}, low power {environment['low_power_mode']}, {dropped} dropped")
    wanted = 2 * RUNS_PER_BLOCK
    if any(len(found) < wanted for runs in valid.values() for found in runs.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    controls = {setup: counted_over_expected(runs[CONTROL]) for setup, runs in valid.items()}
    print(f"counted/known for our own load: {', '.join(map(str, controls.values()))}")
    print(f"largest difference between one pass and single passes: {worst_error:.5f}")
    if not all(map(within, controls.values())) or worst_error > MAX_ERROR:
        print("INVALID: the counters or the models cannot be trusted here")
        return 1
    for setup, runs in valid.items():
        report(setup, runs)

    print("\nif arithmetic makes the pass longer, 4 bits make it relatively longer still:")
    eight, four = (times(valid[setup], DECIDING) for setup in (PAPER, FOUR_BITS))
    print(f"8 bits {eight}, 4 bits {four}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
