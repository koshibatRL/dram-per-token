"""How many DRAM banks does this Mac have, and which addresses share one?

Two reads that need different rows of the same bank have to wait for each other. The share of such
pairs among random addresses is one over the number of banks. The criteria were fixed before the
first run; see docs/specs.
"""

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import wait_until_quiet

SEEDS = (4, 5, 6)  # not those of the first try; a new process each, so the memory lies elsewhere
CHANNELS, BANKS = 16, 16  # a 256-bit bus of 16-bit channels; banks per channel in LPDDR5
ALLOWED = 0.05
GROUPED = 0.9  # of the pairs that both collide with a third address
SPREAD = 0.1  # collisions within a page, relative to random pairs
ROW_CYCLE_NS = 61.25  # tRC of LPDDR5-6400

Found = Mapping[str, Any]


def share(found: Found, kind: str) -> float:
    return float(found[kind]["slow"] / found[kind]["pairs"])


def verdicts(runs: Sequence[Found]) -> dict[str, bool]:
    expected = CHANNELS * BANKS
    return {
        f"{expected} banks": all(
            abs(1 / share(run, "random") / expected - 1) < ALLOWED for run in runs
        ),
        "collisions form groups": all(share(run, "related") > GROUPED for run in runs),
        "a page never needs a bank twice": all(
            share(run, "page") < SPREAD * share(run, "random") for run in runs
        ),
    }


def report(runs: Sequence[Found]) -> None:
    print(
        "       usual pair   colliding    one in   extra    both collide with a third   in one page"
    )
    for run in runs:
        one_in = 1 / share(run, "random")
        print(
            f"{run['usual_ns']:14.0f} ns  {run['random']['slow']:9d}  {one_in:7.1f}"
            f"  {run['random']['extra_ns']:4.1f} ns  {share(run, 'related'):12.1%} of"
            f" {run['related']['pairs']:4d} pairs   {share(run, 'page'):8.4%}"
        )
        near = run["same_256_bytes"]["mean_extra_ns"]
        print(
            f"{'':14s}     halves of the same 256 bytes: {near:+.1f} ns;"
            f" other pairs in a page: {run['page_mean_extra_ns']:+.1f} ns"
        )
    print(f"the standard allows a new row in the same bank after {ROW_CYCLE_NS} ns")
    for claim, holds in verdicts(runs).items():
        print(f"{claim}: {'YES' if holds else 'NO'}")


def measure(seeds: Sequence[int]) -> list[Found]:
    runs = []
    for seed in seeds:
        wait_until_quiet()
        done = subprocess.run(
            [str(ROOT / "build" / "bank_pairs"), str(seed)],
            check=True,
            capture_output=True,
            text=True,
        )
        runs.append(json.loads(done.stdout))
    return runs


def main() -> int:
    environment = describe()
    runs = measure(SEEDS)
    out = ROOT / "results" / "banks.json"
    out.write_text(json.dumps({"environment": environment, "runs": runs}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
