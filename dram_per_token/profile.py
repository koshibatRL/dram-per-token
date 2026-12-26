"""Show what a step of your own MLX code reads from DRAM, and whether DRAM decides its time.

    python -m dram_per_token.profile SCRIPT.py [--python PATH] [--json OUT]

SCRIPT.py defines `steps`, a dictionary of functions that each do one step and wait for its result.
It runs with the Python given by --python, which needs MLX and NumPy. See examples/.
Metal reports 0.1 to 0.2 ms too little for each step, so let a step run for 5 ms or more.
"""

import argparse
import json
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.dram_share import (
    CACHE,
    LOOP,
    MIN_SLOWDOWN,
    Arms,
    gpu_ms,
    measure,
    share,
    slowdown,
    usable,
    verdict,
)
from dram_per_token.measure import Ratio, ask, counted_over_expected, load_program, within

RUNS = 6
SHORT_MS = 5


@dataclass(frozen=True)
class Profile:
    gigabytes: float  # read from DRAM by the GPU per step
    step_ms: float
    gpu_ms: float  # of which the GPU was running
    dram_share: Ratio

    @property
    def gb_per_s(self) -> float:
        """While the GPU was running."""
        return self.gigabytes / self.gpu_ms * 1e3


def summarize(arms: Arms, loop: Arms) -> Profile:
    alone = arms[CACHE]
    return Profile(
        gigabytes=statistics.median(r.counted_bytes / r.sweeps for r in alone) / 1e9,
        step_ms=statistics.median(r.sweep_ms for r in alone),
        gpu_ms=statistics.median(gpu_ms(r) for r in alone),
        dram_share=share(arms, loop),
    )


def check_loop(loop: Arms) -> None:
    """Stop unless the load of known size was counted right and suffers when bandwidth is taken."""
    if not all(within(counted_over_expected(runs)) for runs in loop.values()):
        raise SystemExit("the counted bytes are off for a load of known size")
    if slowdown(loop).low <= MIN_SLOWDOWN:
        raise SystemExit("taking bandwidth away has too little effect on this machine")


def profile(load: Sequence[str], runs: int = RUNS) -> dict[str, Profile]:
    """Measure every step of a program that speaks the protocol of src/user_load.py."""
    with load_program(load) as model:
        assert model.stdout is not None
        ready = model.stdout.readline()
        if not ready:
            raise SystemExit("the script stopped before its first step")
        names: list[str] = json.loads(ready)["steps"]
        for i in range(len(names)):
            ask(model, str(i), 1)
    found = measure(load, [str(i) for i in range(len(names))], random.Random(0), runs)
    valid = {
        name: {arm: [r for r in rs if usable(r, arm)] for arm, rs in arms.items()}
        for name, arms in found.items()
    }
    if any(len(rs) < runs for arms in valid.values() for rs in arms.values()):
        raise SystemExit("too few quiet runs; close other programs and try again")
    check_loop(valid[LOOP])
    return {name: summarize(valid[str(i)], valid[LOOP]) for i, name in enumerate(names)}


def main() -> int:
    parser = argparse.ArgumentParser(prog="dram_per_token.profile")
    parser.add_argument("script", type=Path)
    parser.add_argument("--python", default=str(ROOT / "build" / "mlx-lm-env" / "bin" / "python"))
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    load = [options.python, str(ROOT / "src" / "user_load.py"), str(options.script)]
    found = profile(load)
    width = max(map(len, found))
    print(f"{'step':{width}s}  GB read   step ms    GPU ms  GB/s while running  share of DRAM")
    for name, one in found.items():
        print(
            f"{name:{width}s} {one.gigabytes:8.3f} {one.step_ms:9.2f} {one.gpu_ms:9.2f}"
            f" {one.gb_per_s:19.1f}  {one.dram_share}: {verdict(one.dram_share)}"
        )
    if short := [name for name, one in found.items() if one.gpu_ms < SHORT_MS]:
        print(f"GPU time and GB/s are off for steps under {SHORT_MS} ms: {', '.join(short)}")
    if options.json:
        saved = {name: asdict(one) for name, one in found.items()}
        options.json.write_text(json.dumps(saved, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
