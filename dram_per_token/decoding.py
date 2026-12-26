"""Run speculative decoding from end to end: speed, and bytes read per token that comes out.

mlx-lm runs unchanged. The time of each cycle is compared with what the separate passes in
results/speculative.json add up to. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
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
from dram_per_token.speculative import CURRENT, DRAFT, PAPER, SETUPS, command

DRAFTS = (0, 1, 2, 4, 6)
PROMPTS = 8
# Each version answers half of the prompts early and half late, so drift favours neither.
BLOCKS = ((PAPER, range(4)), (CURRENT, range(8)), (PAPER, range(4, 8)))
WIDER = tuple(f"verify {count}" for count in (5, 6, 7, 8, 10, 12))  # if re-tokenizing adds tokens
RUN_MS = 200
MAX_TRIES = 8
EXPLAINED = 0.10

Runs = Mapping[str, Sequence[Run]]


def name_of(drafts: int, prompt: int) -> str:
    return f"k{drafts} {prompt}"


def cycle_ms(drafts: int, passes: Mapping[str, float]) -> float:
    """What a cycle costs if checking and drafting take as long as they do on their own."""
    return passes[f"verify {drafts + 1}"] + drafts * passes[DRAFT] / 4


def separate_passes(setup: str) -> dict[str, float]:
    saved = json.loads((ROOT / "results" / "speculative.json").read_text())["runs"][setup]
    return {
        name: statistics.median(run["sweep_ms"] for run in runs if run["valid"])
        for name, runs in saved.items()
    }


def judge_speed(found: Ratio) -> str:
    if found.low > 1:
        return "FASTER"
    return "SLOWER" if found.high < 1 else "UNDECIDED"


def break_even(cycle: float, token: float, drafts: int) -> float:
    """Share of the drafts that must be accepted for a cycle to pay for itself."""
    return (cycle / token - 1) / drafts


def collect() -> dict[str, dict[str, list[Run]]]:
    rng = random.Random(0)
    everything: dict[str, dict[str, list[Run]]] = {PAPER: {}, CURRENT: {}}
    for setup, prompts in BLOCKS:
        runs = everything[setup]
        with load_program() as control, load_program(command(*SETUPS[setup])) as model:
            assert model.stdout is not None
            model.stdout.readline()  # printed once both models are ready
            for prompt in prompts:
                names = [name_of(drafts, prompt) for drafts in DRAFTS]
                names += [CONTROL, *(WIDER if setup == PAPER else ())]
                programs = {n: control if n == CONTROL else model for n in (*names, *IDLE)}
                for _ in range(MAX_TRIES):
                    found = measure_round(programs, names, rng, RUN_MS)
                    for name, run in found.items():
                        runs.setdefault(name, []).append(run)
                    names = [name for name, run in found.items() if not run.valid]
                    if not names:
                        break
    return everything


def report(setup: str, runs: Runs) -> None:
    by_drafts = {k: [runs[name_of(k, p)][0] for p in range(PROMPTS)] for k in DRAFTS}
    plain, passes = by_drafts[0], separate_passes(setup)

    def compare(found: Sequence[Run], value: Callable[[Run, Run], float]) -> Ratio:
        return ratio([value(run, base) for run, base in zip(found, plain, strict=True)], [1.0])

    print(f"\n== {setup}")
    print("drafts  accepted  GB/token  counted/calculated          ms/token  vs no drafts")
    for drafts, found in by_drafts.items():
        accepted = sum(run.details["accepted"] for run in found)
        drafted = sum(run.details["drafted"] for run in found)
        gigabytes = statistics.median(run.counted_bytes / run.sweeps for run in found) / 1e9
        ms = statistics.median(run.sweep_ms for run in found)
        speed = compare(found, lambda run, base: base.sweep_ms / run.sweep_ms)
        share = f"{accepted / drafted:7.0%}" if drafted else "       "
        print(
            f"{drafts:6d}  {share}  {gigabytes:8.3f}  {counted_over_expected(found)}  {ms:8.2f}"
            f"  {speed}" + (f" {judge_speed(speed)}" if drafts else "")
        )
    print("drafts  ms/cycle  vs separate passes          break-even  same text as without drafts")
    token = statistics.median(run.sweep_ms for run in plain)
    for drafts, found in by_drafts.items():
        if not drafts:
            continue
        cycles = [run.seconds * 1e3 / run.details["passes"] for run in found]
        explained = ratio([cycle / cycle_ms(drafts, passes) for cycle in cycles], [1.0])
        verdict = "EXPLAINED" if within(explained, EXPLAINED) else "NOT EXPLAINED"
        cycle = statistics.median(cycles)
        same = sum(
            run.details["tokens"] == base.details["tokens"]
            for run, base in zip(found, plain, strict=True)
        )
        print(
            f"{drafts:6d}  {cycle:8.2f}  {explained} {verdict:13s}"
            f"  {break_even(cycle, token, drafts):6.0%}  {same}/{PROMPTS}"
        )


def main() -> int:
    environment = describe()
    everything = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "decoding.json"
    saved = {
        setup: {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
        for setup, runs in everything.items()
    }
    out.write_text(json.dumps({"environment": environment, "runs": saved}) + "\n")

    valid = {
        setup: {name: [run for run in found if run.valid] for name, found in runs.items()}
        for setup, runs in everything.items()
    }
    tried = [run for runs in everything.values() for found in runs.values() for run in found]
    dropped = sum(not run.valid for run in tried)
    print(f"{environment['power']}, low power {environment['low_power_mode']}, ", end="")
    print(f"{dropped} of {len(tried)} runs dropped")
    if any(not found for runs in valid.values() for found in runs.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    controls = {setup: counted_over_expected(runs[CONTROL]) for setup, runs in valid.items()}
    print(f"counted/known for our own load: {', '.join(map(str, controls.values()))}")
    if not all(map(within, controls.values())):
        print("INVALID: the counters cannot be trusted here")
        return 1
    for setup, runs in valid.items():
        report(setup, runs)
    print(f"\npasses over more tokens, {PAPER}:")
    for name in WIDER:
        found = valid[PAPER][name]
        ms = statistics.median(run.sweep_ms for run in found)
        print(f"{name:9s} {ms:7.2f} ms  counted/calculated {counted_over_expected(found)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
