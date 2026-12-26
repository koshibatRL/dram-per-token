"""Measure the highest DRAM read bandwidth the GPU reaches, and check the GPU counter."""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from dram_per_token.counters import ROOT, record
from dram_per_token.environment import describe

GPU_LOAD = ROOT / "build" / "gpu_load"
MEGABYTES = 1024
LOAD_S = 0.3
REPEATS = 5
INTERVAL_MS = 2
TOLERANCE = 0.05


def main() -> int:
    environment = describe()
    lines: list[str] = []
    with record(INTERVAL_MS) as recording:
        time.sleep(0.1)
        for _ in range(REPEATS):
            command = [str(GPU_LOAD), str(MEGABYTES), str(LOAD_S)]
            done = subprocess.run(command, check=True, capture_output=True, text=True)
            lines += done.stdout.splitlines()
            time.sleep(0.3)
    runs = [json.loads(line) for line in lines]
    for run in runs:
        t0, t1 = int(run["t0_ns"]), int(run["t1_ns"])
        run["gb_per_s"] = run["bytes"] / (t1 - t0)
        run["counted_ratio"] = recording.log.bytes_between("gpu_rd", t0, t1) / run["bytes"]

    print("chunk     GB/s median  (min-max)        counted/known (min-max)")
    best = 0.0
    for chunk in sorted({run["chunk_bytes"] for run in runs}):
        group = [run for run in runs if run["chunk_bytes"] == chunk]
        speed = [run["gb_per_s"] for run in group]
        ratio = [run["counted_ratio"] for run in group]
        best = max(best, statistics.median(speed))
        print(
            f"{chunk:6d} B  {statistics.median(speed):9.1f}  ({min(speed):.1f}-{max(speed):.1f})"
            f"    {statistics.median(ratio):.3f} ({min(ratio):.3f}-{max(ratio):.3f})"
        )
    middle = statistics.median(run["counted_ratio"] for run in runs)
    passed = abs(middle - 1) <= TOLERANCE
    power = f"{environment['power']}, low power {environment['low_power_mode']}"
    print(f"\nGPU peak: {best:.1f} GB/s  ({power})")
    print(f"GPU counter within ±{TOLERANCE:.0%}: {'PASS' if passed else 'FAIL'} ({middle:.3f})")

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "gpu_peak.json"
    report = {"environment": environment, "peak_gb_per_s": best, "runs": runs}
    out.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
