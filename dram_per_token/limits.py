"""Find out what takes the time in a pass over a few tokens: reading DRAM, or something else.

Two levers move the bytes and leave the arithmetic alone: the same experts for every token, and
half the bits per weight. If time follows the bytes, DRAM sets it. The criteria were fixed before
this program's first run; see docs/specs. Expert layers have random weights in the shapes of real
models, so they show the cost of a choice of experts, not how often real models make it.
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
    Ratio,
    Run,
    counted_over_expected,
    judge,
    load_program,
    measure_round,
    ratio,
    within,
)
from dram_per_token.speculative import SAME_TIME, judge_reads
from dram_per_token.speculative import command as dense_command

ENVIRONMENT = "mlx-lm-env"
EXPERTS = ("LFM2.5-8B-A1B", "MiniCPM5-15B-A2.5B")  # the shapes; no weights are downloaded
DENSE = {"dense, 8 bits": 8, "dense, 4 bits": 4}
PASSES = ("verify 1", "verify 5", "verify 8")
DIFFERENT, SAME, MIXED = "different", "same", "0.45"
LAYERS = (
    *("experts 4 1 different", "experts 4 5 different", "experts 4 5 same", "experts 4 5 0.45"),
    *("experts 4 8 different", "experts 4 8 same", "experts 4 8 0.45"),
    *("experts 8 1 different", "experts 8 5 different", "experts 8 5 same"),
    *("rows 4 1 -", "rows 4 2 -", "rows 4 3 -", "rows 4 5 -", "rows 4 8 -"),
    *("rows 8 1 -", "rows 8 8 -"),
)
BLOCKS = 2
RUNS_PER_BLOCK = 5
MAX_ROUNDS = 25
RUN_MS = 160
FOLLOWS = 0.85  # time below this share, once the bytes are, means that time follows the bytes
WORTH_GROUPING = 2.0  # eight rows of an expert at once must cost less than two rows one by one

Block = Mapping[str, Sequence[Run]]


def command(setup: str) -> list[str]:
    if setup in DENSE:
        return dense_command(ENVIRONMENT, DENSE[setup])
    *sandbox, _, _, _, _ = dense_command(ENVIRONMENT, 4)
    return [*sandbox, str(ROOT / "src" / "expert_load.py"), setup]


def settings(setup: str) -> list[str]:
    return [*(PASSES if setup in DENSE else LAYERS), CONTROL]


def measure_block(setup: str, rng: random.Random) -> dict[str, list[Run]]:
    runs: dict[str, list[Run]] = {name: [] for name in settings(setup)}
    with load_program() as control, load_program(command(setup)) as model:
        assert model.stdout is not None
        model.stdout.readline()  # printed once the weights are ready
        programs = {name: control if name == CONTROL else model for name in (*runs, *IDLE)}
        for _ in range(MAX_ROUNDS):
            names = [n for n, rs in runs.items() if sum(r.valid for r in rs) < RUNS_PER_BLOCK]
            if not names:
                break
            names = list(dict.fromkeys([*names, CONTROL]))  # our own load is in every round
            for name, run in measure_round(programs, names, rng, RUN_MS).items():
                runs[name].append(run)
    return runs


def amounts(block: Block, name: str, base: str) -> Ratio:
    top, bottom = ([r.counted_bytes / r.sweeps for r in block[n]] for n in (name, base))
    return ratio(top, bottom)


def times(block: Block, name: str, base: str) -> Ratio:
    return ratio([r.sweep_ms for r in block[name]], [r.sweep_ms for r in block[base]])


def judge_limit(amount: Ratio, time: Ratio) -> str:
    """Does the time go down with the bytes when the arithmetic stays the same?"""
    if judge(amount, FOLLOWS) != "below":
        return "UNDECIDED"  # the lever did not move the bytes
    return {"below": "DRAM", "above": "NOT DRAM"}.get(judge(time, FOLLOWS), "UNDECIDED")


def agreed(verdicts: Sequence[str]) -> str:
    """A verdict counts only if every block reaches it alone."""
    return verdicts[0] if len(set(verdicts)) == 1 else "UNDECIDED"


def pooled(blocks: Sequence[Block]) -> dict[str, list[Run]]:
    return {name: [run for block in blocks for run in block[name]] for name in blocks[0]}


def median_ms(runs: Sequence[Run]) -> float:
    return statistics.median(run.sweep_ms for run in runs)


def table(blocks: Sequence[Block], setup: str) -> None:
    runs = pooled(blocks)
    own = statistics.median(run.gb_per_s for run in runs[CONTROL])
    print(f"\n== {setup}; our own load reads {own:.1f} GB/s")
    print("pass                      GB read  /calculated  asked/read     ms   blocks        GB/s")
    for name in settings(setup)[:-1]:
        found = runs[name]
        gigabytes = statistics.median(r.counted_bytes / r.sweeps for r in found) / 1e9
        calculated = statistics.median(r.counted_bytes / r.expected_bytes for r in found)
        asked = statistics.median(r.details["asked_bytes"] / r.counted_bytes for r in found)
        each = "/".join(f"{median_ms(block[name]):.2f}" for block in blocks)
        speed = statistics.median(r.gb_per_s for r in found)
        print(
            f"{name:24s} {gigabytes:8.3f} {calculated:10.3f} {asked:11.2f}"
            f" {median_ms(found):8.2f}   {each:12s} {speed:6.1f}"
        )


def report_dense(blocks: Sequence[Block], setup: str) -> None:
    table(blocks, setup)
    for name in PASSES[1:]:
        reads = agreed([judge_reads(amounts(b, name, PASSES[0])) for b in blocks])
        longer = agreed([judge(times(b, name, PASSES[0]), SAME_TIME) for b in blocks])
        time = {"below": "ABOUT THE SAME", "above": "LONGER"}.get(longer, "UNDECIDED")
        shares = [
            ratio([r.gb_per_s for r in b[name]], [r.gb_per_s for r in b[CONTROL]]) for b in blocks
        ]
        full = agreed([judge(share, ROOM_BELOW) for share in shares])
        limited = {"below": "NO", "above": "NOT RULED OUT"}.get(full, "UNDECIDED")
        print(
            f"{name}: {reads}, {time} {times(pooled(blocks), name, PASSES[0])};"
            f" limited by bandwidth: {limited}, {shares[0].value:.2f}/{shares[1].value:.2f}"
        )


def report_experts(blocks: Sequence[Block], setup: str) -> None:
    table(blocks, setup)
    runs = pooled(blocks)
    for bits in (4, 8):
        same, base = f"experts {bits} 5 {SAME}", f"experts {bits} 5 {DIFFERENT}"
        found = [judge_limit(amounts(b, same, base), times(b, same, base)) for b in blocks]
        print(
            f"{bits} bits, 5 tokens, same experts instead of different ones: bytes"
            f" {amounts(runs, same, base)}, time {times(runs, same, base)}: {agreed(found)}"
        )
    rows = agreed([judge(times(b, "rows 4 8 -", "rows 4 1 -"), WORTH_GROUPING) for b in blocks])
    print(
        f"4 bits, eight rows at once against one: {times(runs, 'rows 4 8 -', 'rows 4 1 -')}:"
        f" {'WORTH GROUPING' if rows == 'below' else 'NOT SHOWN TO BE WORTH IT'}"
    )


def main() -> int:
    setups = (*DENSE, *EXPERTS)
    environment = describe()
    rng = random.Random(0)
    everything: dict[str, list[dict[str, list[Run]]]] = {setup: [] for setup in setups}
    for turn in range(BLOCKS):  # there and back, so that drift favours none of them
        for setup in setups if turn % 2 == 0 else reversed(setups):
            everything[setup].append(measure_block(setup, rng))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "limits.json"
    saved = {
        setup: [
            {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in block.items()}
            for block in blocks
        ]
        for setup, blocks in everything.items()
    }
    out.write_text(json.dumps({"environment": environment, "runs": saved}, indent=1) + "\n")

    valid = {
        setup: [{n: [r for r in rs if r.valid] for n, rs in block.items()} for block in blocks]
        for setup, blocks in everything.items()
    }
    every = [
        run for blocks in everything.values() for b in blocks for rs in b.values() for run in rs
    ]
    dropped = sum(not run.valid for run in every)
    print(f"{environment['power']}, low power {environment['low_power_mode']}")
    print(f"{dropped} of {len(every)} runs dropped")
    if any(len(rs) < RUNS_PER_BLOCK for bs in valid.values() for b in bs for rs in b.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1
    for setup, blocks in valid.items():
        runs = pooled(blocks)
        checked = {CONTROL: counted_over_expected(runs[CONTROL])}
        for name in settings(setup)[:-1]:
            if setup in DENSE or name.startswith("rows") or name.endswith(DIFFERENT):
                checked[name] = counted_over_expected(runs[name])
        wrong = {name: str(found) for name, found in checked.items() if not within(found)}
        if wrong:
            print(f"INVALID: {setup}: counted bytes are off: {wrong}")
            return 1
    for setup, blocks in valid.items():
        (report_dense if setup in DENSE else report_experts)(blocks, setup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
