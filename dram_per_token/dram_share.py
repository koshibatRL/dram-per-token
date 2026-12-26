"""Find out how much of a pass's time DRAM decides, by taking bandwidth away from the GPU.

Four CPU cores read either from DRAM or, with the same instructions, from their cache. What only
waits for DRAM slows down in the first case as much as a plain read loop does; pure arithmetic does
not slow down at all. The share says where a pass lies between the two. The arithmetic of the pass
stays exactly the same. The criteria were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.limits import DIFFERENT, ENVIRONMENT, EXPERTS, FOLLOWS
from dram_per_token.limits import command as limits_command
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    MAX_OTHER_BYTES_PER_S,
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
from dram_per_token.speculative import command as dense_command

CACHE, DRAM = "cache", "DRAM"  # where the CPU cores read from
RIVAL_BYTES = {CACHE: 1 << 20, DRAM: 256 << 20}  # per thread
MIN_TAKEN_BYTES_PER_S = 40e9  # by the CPU, or the lever is too weak to see anything
LOOP = CONTROL  # limited by DRAM
OTHER_LOOP = "sweep 8192 2048 light pairs each"  # as well, with other instructions
COMPUTE = "sweep 8192 2048 compute pairs each"  # limited by arithmetic
OWN = (LOOP, OTHER_LOOP, COMPUTE)
DENSE = {f"dense, {bits} bits": bits for bits in (8, 6, 4, 3)}
PASSES = ("verify 1", "verify 5", "verify 8", "plain 4", "draft 4")
LAYERS = (
    *("experts 4 1 different", "experts 4 5 different", "experts 4 5 0.45", "experts 4 5 same"),
    *("grouped 4 5 0.45", "grouped 4 5 same", "experts 4 8 0.45", "grouped 4 8 0.45"),
    *("experts 8 5 different", "experts 8 5 same", "grouped 8 5 same"),
)
RUNS = 10
MAX_ROUNDS = 40
RUN_MS = 160
HALF = 0.5
MIN_SLOWDOWN = 1.2  # of the read loop
MAX_COMPUTE_SHARE = 0.1
SAME_BYTES = 0.9  # reading at least this much of what mlx-lm reads

Arms = Mapping[str, Sequence[Run]]


def usable(run: Run, arm: str) -> bool:
    others = run.other_bytes_per_s
    enough = others >= MIN_TAKEN_BYTES_PER_S if arm == DRAM else others <= MAX_OTHER_BYTES_PER_S
    return run.steady and enough


def gpu_ms(run: Run) -> float:
    """How long the GPU ran for one step."""
    found = run.details.get("gpu_ms")
    return float(found) if found else run.seconds * 1e3 / run.details["passes"]


def slowdown(arms: Arms) -> Ratio:
    return ratio([gpu_ms(r) for r in arms[DRAM]], [gpu_ms(r) for r in arms[CACHE]])


def share(arms: Arms, loop: Arms, draws: int = 4000) -> Ratio:
    """Slowdown relative to that of the read loop: 1 waits only for DRAM, 0 does not notice it."""
    rng = random.Random(0)
    sides = [[gpu_ms(r) for r in found[arm]] for found in (arms, loop) for arm in (DRAM, CACHE)]

    def value(samples: Sequence[Sequence[float]]) -> float:
        top, base, loop_top, loop_base = map(statistics.median, samples)
        return (top / base - 1) / (loop_top / loop_base - 1)

    estimates = sorted(value([rng.choices(s, k=len(s)) for s in sides]) for _ in range(draws))
    return Ratio(value(sides), estimates[int(draws * 0.025)], estimates[int(draws * 0.975)])


def verdict(found: Ratio) -> str:
    return {"above": "MOSTLY DRAM", "below": "MOSTLY NOT DRAM"}.get(judge(found, HALF), "UNDECIDED")


def command(setup: str) -> list[str]:
    return dense_command(ENVIRONMENT, DENSE[setup]) if setup in DENSE else limits_command(setup)


def measure(
    load: Sequence[str],
    passes: Sequence[str],
    rng: random.Random,
    wanted_runs: int = RUNS,
    rest_s: float = 0,
) -> dict[str, dict[str, list[Run]]]:
    """Runs of every pass of a load program and of our own loads, by where the CPU reads from."""
    names = [*passes, *OWN]
    runs: dict[str, dict[str, list[Run]]] = {name: {CACHE: [], DRAM: []} for name in names}
    with (
        load_program() as own,
        load_program([str(ROOT / "build" / "rival")]) as rival,
        load_program(load) as model,
    ):
        assert model.stdout is not None
        model.stdout.readline()  # printed once the weights are ready
        programs = {name: own if name in OWN else model for name in (*names, *IDLE)}

        def start(arm: str) -> None:
            ask(rival, str(RIVAL_BYTES[arm]))
            time.sleep(0.05)  # until the cores run at full speed

        for _ in range(MAX_ROUNDS):
            for arm in rng.sample((CACHE, DRAM), 2):
                missing = [
                    n for n in names if sum(usable(r, arm) for r in runs[n][arm]) < wanted_runs
                ]
                if not missing:
                    continue
                wanted = list(dict.fromkeys([*missing, *OWN]))  # these are in every round
                time.sleep(rest_s)
                try:
                    found = measure_round(programs, wanted, rng, RUN_MS, partial(start, arm))
                finally:
                    ask(rival, "0")
                for name, run in found.items():
                    runs[name][arm].append(run)
    return runs


def report(runs: Mapping[str, Arms], setup: str) -> None:
    loop = runs[LOOP]
    taken = statistics.median(r.other_bytes_per_s for r in loop[DRAM]) / 1e9
    print(f"\n== {setup}; the CPU takes {taken:.0f} GB/s, the read loop slows {slowdown(loop)}")
    print("pass                       GPU ms      GB/s while running   slowdown  share of DRAM")
    for name, arms in runs.items():
        ms = [statistics.median(gpu_ms(r) for r in arms[arm]) for arm in (CACHE, DRAM)]
        steps = [r.details.get("passes", r.sweeps) for r in arms[CACHE]]
        moved = [r.counted_bytes / n for r, n in zip(arms[CACHE], steps, strict=True)]
        speed = statistics.median(moved) / ms[0] / 1e6
        found = share(arms, loop)
        label = name.removeprefix("sweep 8192 2048 ").removesuffix(" pairs each")
        print(
            f"{label:24s} {ms[0]:6.2f} {ms[1]:6.2f} {speed:12.1f}"
            f" {slowdown(arms).value:18.3f}  {found}: {verdict(found)}"
        )


def report_grouping(runs: Mapping[str, Arms]) -> None:
    """The same results from the same experts, with the arithmetic done differently."""
    if any(name.startswith("grouped") for name in runs):
        print("grouped against mlx-lm         bytes                        GPU time")
    for name in runs:
        if name.startswith("grouped"):
            new, old = (runs[n][CACHE] for n in (name, name.replace("grouped", "experts")))
            new_bytes, old_bytes = ([r.counted_bytes / r.sweeps for r in rs] for rs in (new, old))
            read = ratio(new_bytes, old_bytes)
            time = ratio([gpu_ms(r) for r in new], [gpu_ms(r) for r in old])
            once = [r.counted_bytes / r.sweeps / r.details["distinct_bytes"] for r in new]
            faster = judge(read, SAME_BYTES) == "above" and judge(time, FOLLOWS) == "below"
            print(
                f"{name:24s} {read}  {time}; reads each expert {statistics.median(once):.2f} times"
                f"{': ARITHMETIC WAS THE LIMIT' if faster else ''}"
            )


def problems(runs: Mapping[str, Arms], setup: str) -> dict[str, str]:
    """Whatever makes the measurement void, by setting."""
    wrong = {}
    for name, arms in runs.items():
        if name not in OWN and setup not in DENSE and not name.endswith(DIFFERENT):
            continue  # repeated experts may or may not be read again
        for arm, found in arms.items():
            if not within(counted := counted_over_expected(found)):
                wrong[f"{name}, {arm}"] = f"counted/calculated {counted}"
    if slowdown(runs[LOOP]).low <= MIN_SLOWDOWN:
        wrong[LOOP] = f"slows down only {slowdown(runs[LOOP])}"
    if share(runs[COMPUTE], runs[LOOP]).high >= MAX_COMPUTE_SHARE:
        wrong[COMPUTE] = f"slows down with share {share(runs[COMPUTE], runs[LOOP])}"
    return wrong


def experiment(
    passes: Mapping[str, Sequence[str]],
    out: Path,
    details: Callable[[str, Mapping[str, Arms]], None],
) -> int:
    """Measure the passes of every setup, save all runs, and report them if they can be trusted."""
    environment = describe()
    rng = random.Random(0)
    everything = {setup: measure(command(setup), names, rng) for setup, names in passes.items()}
    saved = {
        setup: {
            name: {
                arm: [asdict(r) | {"usable": usable(r, arm)} for r in rs]
                for arm, rs in arms.items()
            }
            for name, arms in runs.items()
        }
        for setup, runs in everything.items()
    }
    out.write_text(json.dumps({"environment": environment, "runs": saved}, indent=1) + "\n")

    valid = {
        setup: {
            name: {arm: [r for r in rs if usable(r, arm)] for arm, rs in arms.items()}
            for name, arms in runs.items()
        }
        for setup, runs in everything.items()
    }
    every = [r for runs in everything.values() for arms in runs.values() for r in arms.values()]
    kept = [r for runs in valid.values() for arms in runs.values() for r in arms.values()]
    print(f"{environment['power']}, low power {environment['low_power_mode']}")
    print(f"{sum(map(len, every)) - sum(map(len, kept))} of {sum(map(len, every))} runs dropped")
    if any(len(found) < RUNS for found in kept):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    void = {setup: found for setup, runs in valid.items() if (found := problems(runs, setup))}
    for setup, runs in valid.items():
        report(runs, setup)
        details(setup, runs)
    if void:
        print(f"\nINVALID: {json.dumps(void, indent=1)}")
        return 1
    return 0


def main() -> int:
    passes = dict.fromkeys(DENSE, PASSES) | dict.fromkeys(EXPERTS, LAYERS)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "dram_share.json"
    return experiment(passes, out, lambda _, runs: report_grouping(runs))


if __name__ == "__main__":
    sys.exit(main())
