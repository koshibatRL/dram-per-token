"""Does drafting help an 8-bit model and a 4-bit one alike? Whole answers to 32 prompts.

Both read their weights once per check, so drafting saves the same share of the bytes. Whether it
saves time depends on how much of a check DRAM decides. The criteria were fixed before the first
run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from math import log
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.limits import ENVIRONMENT
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    Ratio,
    Run,
    counted_over_expected,
    load_program,
    measure_round,
    ratio,
    within,
)
from dram_per_token.speculative import command

BITS = (8, 4)
DRAFTS = (0, 1, 2, 4)
PROMPTS = 32
RUNS = 3
MAX_TRIES = 12
LEVEL = 0.05

Runs = Mapping[str, Sequence[Run]]


def name_of(bits: int, drafts: int, prompt: int) -> str:
    return f"a{drafts}/{bits} {prompt}"


def signed_rank(logs: Sequence[float]) -> float:
    """Two-sided p-value of Wilcoxon's signed-rank test, exact without ties."""
    ordered = sorted(logs, key=abs)
    above = sum(rank for rank, value in enumerate(ordered, 1) if value > 0)
    size = len(ordered)
    ways = [1] + [0] * (size * (size + 1) // 2)  # sums of ranks, by how many signs give them
    for rank in range(1, size + 1):
        for total in range(len(ways) - 1, rank - 1, -1):
            ways[total] += ways[total - rank]
    tail = sum(ways[: min(above, len(ways) - 1 - above) + 1])
    return float(min(1.0, 2 * tail / 2**size))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """The same p-values, corrected for having made several comparisons."""
    out, largest = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        largest = max(largest, min(1.0, p * (len(p_values) - i)))
        out[name] = largest
    return out


def judge_speed(found: Ratio, p: float) -> str:
    """Both the interval and the corrected test have to say so."""
    if p < LEVEL and found.low > 1:
        return "FASTER"
    return "SLOWER" if p < LEVEL and found.high < 1 else "UNDECIDED"


def collect() -> dict[str, list[Run]]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {}
    with (
        load_program() as control,
        load_program(command(ENVIRONMENT, 8)) as eight,
    ):
        assert eight.stdout is not None
        eight.stdout.readline()  # load the models one after the other: together they need more
        with load_program(command(ENVIRONMENT, 4)) as four:
            assert four.stdout is not None
            four.stdout.readline()
            models = {8: eight, 4: four}
            for prompt in rng.sample(range(PROMPTS), PROMPTS):
                programs = {name_of(b, k, prompt): models[b] for b in BITS for k in DRAFTS}
                names = list(programs)
                programs |= {CONTROL: control} | dict.fromkeys(IDLE, eight)
                for _ in range(MAX_TRIES):
                    missing = [n for n in names if sum(r.valid for r in runs.get(n, [])) < RUNS]
                    if not missing:
                        break
                    for n, run in measure_round(programs, [*missing, CONTROL], rng).items():
                        runs.setdefault(n, []).append(run)
    return runs


def report(runs: Runs) -> None:
    def values(bits: int, drafts: int, value: Callable[[Run], float]) -> list[float]:
        found = (runs[name_of(bits, drafts, p)] for p in range(PROMPTS))
        return [statistics.median(map(value, each)) for each in found]

    ms = {(b, k): values(b, k, lambda r: r.sweep_ms) for b in BITS for k in DRAFTS}
    read = {
        (b, k): values(b, k, lambda r: r.counted_bytes / r.sweeps) for b in BITS for k in DRAFTS
    }
    faster = {
        (b, k): [base / one for base, one in zip(ms[b, 0], ms[b, k], strict=True)]
        for b in BITS
        for k in DRAFTS[1:]
    }
    p = holm({f"{b} {k}": signed_rank([*map(log, each)]) for (b, k), each in faster.items()})
    print("bits  drafts  accepted  GB/token  ms/token  speed against no drafts        p (Holm)")
    for b in BITS:
        for k in DRAFTS:
            found = [r for i in range(PROMPTS) for r in runs[name_of(b, k, i)]]
            drafted = sum(r.details["drafted"] for r in found)
            accepted = sum(r.details["accepted"] for r in found)
            line = (
                f"{b:4d}  {k:6d}  {f'{accepted / drafted:.0%}' if k else '':>8s}"
                f"  {statistics.median(read[b, k]) / 1e9:8.3f}  {statistics.median(ms[b, k]):8.2f}"
            )
            if k:
                speed, corrected = ratio(faster[b, k], [1.0]), p[f"{b} {k}"]
                line += f"  {speed}  {corrected:8.2g} {judge_speed(speed, corrected)}"
            print(line)
    print("\n8 bits against 4 bits, by drafts per check")
    without = [a / b for a, b in zip(ms[8, 0], ms[4, 0], strict=True)]
    shrinks = {}
    for k in DRAFTS:
        longer = [a / b for a, b in zip(ms[8, k], ms[4, k], strict=True)]
        shrinks[f"{k}"] = [one / base for one, base in zip(longer, without, strict=True)]
        more = [a / b for a, b in zip(read[8, k], read[4, k], strict=True)]
        print(f"{k:6d}  time {ratio(longer, [1.0])}  bytes {ratio(more, [1.0])}")
    p = holm({k: signed_rank([*map(log, each)]) for k, each in shrinks.items() if k != "0"})
    for drafts, corrected in p.items():
        change = ratio(shrinks[drafts], [1.0])
        print(f"{drafts:>6s}  time ratio against no drafts {change}  p {corrected:.2g}", end=" ")
        print({"FASTER": "GROWS", "SLOWER": "SHRINKS"}.get(judge_speed(change, corrected), "?"))


def main() -> int:
    environment = describe()
    everything = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "bits.json"
    saved = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in everything.items()}
    out.write_text(json.dumps({"environment": environment, "runs": saved}) + "\n")

    tried = [run for found in everything.values() for run in found]
    valid = {name: [run for run in found if run.valid] for name, found in everything.items()}
    print(f"{environment['power']}, low power {environment['low_power_mode']}, ", end="")
    print(f"{sum(not run.valid for run in tried)} of {len(tried)} runs dropped")
    if any(len(found) < RUNS for found in valid.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    answers = [run for name, found in valid.items() if name != CONTROL for run in found]
    checked = {"our own load": valid[CONTROL], "all answers": answers}
    for name, found in checked.items():
        print(f"{name}: counted/calculated {counted_over_expected(found)}")
    if not all(within(counted_over_expected(found)) for found in checked.values()):
        print("INVALID: the counted bytes are off")
        return 1
    report(valid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
