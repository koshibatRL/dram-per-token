"""Compare the DRAM counters with loads that move a known number of bytes.

A cache in front of DRAM can absorb part of a load. Its share shrinks as the buffer grows,
whereas a counter error would stay constant, so every load runs at several buffer sizes.

Other programs also use DRAM. When their traffic changes between the quiet periods before
and after a load, the baseline is a guess, so that trial is reported but not counted.
"""

import json
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from dram_per_token.counters import ROOT, CounterLog, record
from dram_per_token.environment import describe

KNOWN_LOAD = ROOT / "build" / "known_load"
# The load is multi-threaded so that it dwarfs what the display and other programs do.
MODES = {"read": "total_rd", "write": "total_wr", "zero": "total_wr"}
SIZES_MB = (128, 256, 512, 1024)
REPEATS = 5
LOAD_S = 0.4
QUIET_S = 0.3
SETTLE_NS = 50_000_000
INTERVAL_MS = 5
TOLERANCE = 0.05
MIN_VALID = 3


@dataclass(frozen=True)
class Load:
    mode: str
    megabytes: int
    bytes: int
    t0_ns: int
    t1_ns: int
    quiet_before: tuple[int, int]
    quiet_after: tuple[int, int]


@dataclass(frozen=True)
class Trial:
    mode: str
    megabytes: int
    known_bytes: int
    counted_bytes: float
    other_direction_bytes: float
    quiet_before_bytes_per_s: float
    quiet_after_bytes_per_s: float
    ratio: float
    pcpu_ratio: float
    valid: bool


def baseline_is_stable(before: float, after: float, seconds: float, known_bytes: int) -> bool:
    """The baseline may be off by up to the before/after gap; allow half the tolerance."""
    return abs(before - after) * seconds <= known_bytes * TOLERANCE / 2


def quiet_window() -> tuple[int, int]:
    start = time.monotonic_ns() + SETTLE_NS
    time.sleep(QUIET_S)
    return start, time.monotonic_ns()


def run_loads() -> tuple[list[Load], str]:
    plan = [(mode, size) for mode in MODES for size in SIZES_MB] * REPEATS
    random.Random(0).shuffle(plan)
    loads = []
    with record(INTERVAL_MS) as recording:
        time.sleep(0.2)
        before = quiet_window()
        for mode, size in plan:
            output = subprocess.run(
                [str(KNOWN_LOAD), mode, str(size), str(LOAD_S)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            after = quiet_window()
            done = json.loads(output)
            loads.append(
                Load(mode, size, done["bytes"], done["t0_ns"], done["t1_ns"], before, after)
            )
            before = after
        time.sleep(0.05)
    return loads, recording.raw


def evaluate(load: Load, log: CounterLog) -> Trial:
    column = MODES[load.mode]
    other = "total_wr" if column == "total_rd" else "total_rd"
    seconds = (load.t1_ns - load.t0_ns) / 1e9
    quiet = [load.quiet_before, load.quiet_after]
    baseline = log.rate(column, quiet)
    before, after = (log.rate(column, [window]) for window in quiet)
    counted = log.bytes_between(column, load.t0_ns, load.t1_ns) - baseline * seconds
    pcpu = column.replace("total", "pcpu")
    pcpu_counted = log.bytes_between(pcpu, load.t0_ns, load.t1_ns) - log.rate(pcpu, quiet) * seconds
    other_counted = (
        log.bytes_between(other, load.t0_ns, load.t1_ns) - log.rate(other, quiet) * seconds
    )
    return Trial(
        load.mode, load.megabytes, load.bytes, counted, other_counted, before, after,
        counted / load.bytes, pcpu_counted / load.bytes,
        baseline_is_stable(before, after, seconds, load.bytes),
    )  # fmt: skip


def main() -> int:
    loads, raw = run_loads()
    log = CounterLog.parse(raw.splitlines())
    trials = [evaluate(load, log) for load in loads]

    print("mode   MB    n  counted/known  (min-max)        missing/pass  P-cores only")
    passed = True
    for mode in MODES:
        for size in SIZES_MB:
            group = [t for t in trials if (t.mode, t.megabytes) == (mode, size) and t.valid]
            if len(group) < MIN_VALID:
                print(f"{mode:5s} {size:5d} {len(group):3d}  too few trials with a quiet machine")
                passed &= size != max(SIZES_MB)
                continue
            ratios = [t.ratio for t in group]
            median = statistics.median(ratios)
            pcpu = statistics.median(t.pcpu_ratio for t in group)
            missing_mb = (1 - median) * size
            print(
                f"{mode:5s} {size:5d} {len(group):3d}  {median:12.3f}  "
                f"({min(ratios):.3f}-{max(ratios):.3f})  {missing_mb:8.1f} MB  {pcpu:9.3f}"
            )
            if size == max(SIZES_MB):
                passed &= abs(median - 1) <= TOLERANCE
    print(
        f"\n{sum(not t.valid for t in trials)} of {len(trials)} trials dropped: unstable background"
    )
    print(f"within ±{TOLERANCE:.0%} at {max(SIZES_MB)} MB: {'PASS' if passed else 'FAIL'}")

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "accuracy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"environment": describe(), "trials": [asdict(t) for t in trials]}
    out.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
