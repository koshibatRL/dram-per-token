"""Does the GPU write faster if it takes several steps without the CPU and seldom reads the whole
output matrix?

llama.cpp lets the CPU pick every token, from scores that take a product with the whole output
matrix: a seventh to a fifth of what a step reads. src/llama_chain_b13728.patch lets the GPU take
eight steps in a row. In each, a table 11 times smaller finds the words worth an exact score. The
last step multiplies the output matrix with the states of all eight at once, and so finds every
token that the table missed. This compares the same program in four versions:
  answers  writes answers to everyday texts, and records the power of the computer
  reads    writes a part of them again, and counts the bytes read from DRAM
The criteria were fixed before the final run; see docs/specs.
"""

import json
import os
import random
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from dram_per_token.awake import (
    ASLEEP,
    BLOCKS,
    CALM,
    ENERGY,
    IN_BLOCK,
    SETTING,
    SPEEDS,
    TOKENS,
    Row,
    clocks,
    compared,
    joules,
    judged,
    load_of,
    long_texts,
    ms,
    others,
)
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import STEADY, check_state
from dram_per_token.energy import SETTLE_NS, summarize, watch_power
from dram_per_token.kernels import Build, Rows, collect_in_turns, runs_of, with_build
from dram_per_token.kernels_new import FOLDER, PROGRAMS
from dram_per_token.measure import (
    ask,
    display_on,
    is_quiet,
    load_program,
    wait_until_quiet,
)
from dram_per_token.moe import MAX_SESSIONS, SETUPS, picked
from dram_per_token.moe_time import middle

CHAIN = 8  # steps
TABLES = FOLDER / "chain"
PATCHED = Build(FOLDER / "llama.cpp-b13728-chain" / "build" / "bin", TABLES, settings=(SETTING,))
BUILDS = {
    "b13728": Build(FOLDER / "llama.cpp-b13728" / "build" / "bin", PROGRAMS),
    "ours": PATCHED,
    "chains": PATCHED,
    "chains, table": PATCHED,
}
PLAIN, OURS, CHAINS, TABLE = BUILDS
SEEN = (116, 142, 164, 202, 210, 222)  # texts of the trials, among those with even numbers
COUNTED = 4  # texts whose bytes are counted
OUT = ROOT / "results" / "chain.json"


def texts() -> list[int]:
    """Long texts that neither the table nor a trial has seen."""
    left = [text for text in long_texts() if text % 2 == 0 and text not in SEEN]
    return random.Random(0).sample(left, BLOCKS * IN_BLOCK)


@contextmanager
def prompts(setup: str) -> Iterator[str]:
    """A file with the tokens of the texts, one line each."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        with load_program(load_of(setup, ASLEEP[PLAIN])) as program:
            assert program.stdout is not None
            if not program.stdout.readline():
                raise RuntimeError("the server did not start")
            for text in texts():
                found = ask(program, f"tokens {text}")["tokens"]
                file.write(" ".join(map(str, found)) + "\n")
        file.flush()
        yield file.name


def options(setup: str, version: str, file: str) -> list[str]:
    """The program and its arguments."""
    table = [str(TABLES / f"{setup}.gguf")] if version == TABLE else []
    steps = str(CHAIN if version in (CHAINS, TABLE) else 1)
    return ["chain_load", str(SETUPS[setup].large), file, steps, *table]


def session(load: Sequence[str], numbers: Sequence[int]) -> Row:
    """What one start of the program took for the texts together."""
    with load_program(load) as program:
        assert program.stdout is not None
        if not program.stdout.readline():
            raise RuntimeError(f"did not start: {' '.join(load)}")
        before = clocks()
        with watch_power() as rows:
            found = [ask(program, f"answer {number}", TOKENS) for number in numbers]
        elsewhere = others(before, clocks(), os.getpid())
    start, end = found[0]["t0_ns"], found[-1]["t1_ns"]
    return {
        "ms": sum((x["t1_ns"] - x["t0_ns"]) / 1e6 for x in found),
        "made": sum(x["sweeps"] for x in found),
        "missed": sum(x["missed"] for x in found),
        "tokens": [x["tokens"] for x in found],
        "other_cores": elsewhere / ((end - start) / 1e9),
        **summarize(rows, start + SETTLE_NS, end),
    }


def collect_answers(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    with prompts(setup) as file:
        for block in range(BLOCKS):
            mine = list(range(block * IN_BLOCK, (block + 1) * IN_BLOCK))
            for name in rng.sample(list(BUILDS), len(BUILDS)):
                load = with_build(BUILDS[name], *options(setup, name, file))
                for _ in range(MAX_SESSIONS):
                    state = check_state()
                    wait_until_quiet()
                    row = session(load, mine)
                    quiet = is_quiet() and row["other_cores"] <= CALM
                    about = {"version": name, "block": block, "texts": mine, "valid": quiet}
                    saved.append(row | about | {"at": state["measured_at"]})
                    save()
                    if quiet:
                        break
                else:
                    raise RuntimeError("other programs kept the computer busy")


def collect_reads(setup: str) -> Rows:
    found: Rows = {}
    rounds = [[f"answer {number}"] for number in range(COUNTED)]
    with prompts(setup) as file:
        for name, build in BUILDS.items():
            found |= collect_in_turns({name: build}, options(setup, name, file), [rounds])
    return found


def report_answers(rows: Sequence[Row]) -> bool:
    found = {
        name: sorted(
            (r for r in rows if r["valid"] and r["version"] == name), key=lambda r: int(r["block"])
        )
        for name in BUILDS
    }
    if any([row["block"] for row in each] != list(range(BLOCKS)) for each in found.values()):
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    print("version        ms/token  whole W  GPU W  J/token  missed by the table  other programs")
    for name, each in found.items():
        print(f"{name:13s}  {middle([ms(r) for r in each]):8.2f}", end="")
        print(f"  {middle([r['whole_w'] for r in each]):7.1f}", end="")
        print(f"  {middle([r['gpu_w'] for r in each]):5.1f}", end="")
        print(f"  {middle([joules(r) for r in each]):7.3f}", end="")
        missed, made = (sum(r[key] for r in each) for key in ("missed", "made"))
        print(f"  {missed:3d} of {made:5d} tokens", end="")
        print(f"  {middle([r['other_cores'] for r in each]):5.2f} cores")
    for name in (OURS, PLAIN, CHAINS):
        print(f"{TABLE} / {name}:")
        print(f"  speed  {judged(compared(ms, found[name], found[TABLE]), SPEEDS)}")
        print(f"  energy {judged(compared(joules, found[TABLE], found[name]), ENERGY)}")
    for name in (CHAINS, TABLE, PLAIN):
        same = sum(
            a == b
            for one, other in zip(found[OURS], found[name], strict=True)
            for a, b in zip(one["tokens"], other["tokens"], strict=True)
        )
        print(f"{name}: the same tokens as {OURS} for {same} of {BLOCKS * IN_BLOCK} texts")
    print(f"not judged: speed, {CHAINS} / {OURS}: {compared(ms, found[OURS], found[CHAINS])}")
    half = BLOCKS // 2
    first, second = (sum(map(ms, part)) for part in (found[PLAIN][:half], found[PLAIN][half:]))
    print(f"{PLAIN}, second half against the first: {second / first - 1:+.1%}")
    if abs(second / first - 1) > STEADY:
        print("INVALID: the computer changed during the run")
    return abs(second / first - 1) <= STEADY


def report_reads(rows: Rows) -> bool:
    runs = runs_of(BUILDS, rows)
    if runs is None:
        return False
    names = [f"answer {number}" for number in range(COUNTED)]
    mb = {
        name: [
            runs[f"{name} {x}"][-1].counted_bytes / runs[f"{name} {x}"][-1].sweeps / 1e6
            for x in names
        ]
        for name in BUILDS
    }
    for name, each in mb.items():
        less = middle([a - b for a, b in zip(mb[OURS], each, strict=True)])
        print(f"{name:13s}  {middle(each):7.1f} MB per token, {less:6.1f} MB less than {OURS}")
    return True


def main() -> int:
    parts, setups = picked(("answers", "reads"), SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    with display_on():
        for setup in setups:
            mine = saved.setdefault(setup, {})
            for part in parts:
                if part in mine:
                    mine.setdefault("earlier", []).append(mine.pop(part))
            if "answers" in parts:
                rows: list[Row] = []
                mine["answers"] = {"environment": check_state(), "rows": rows}
                collect_answers(setup, rows, save)
            if "reads" in parts:
                mine["reads"] = {"environment": check_state(), "runs": collect_reads(setup)}
                save()
    usable = True
    for setup, found in saved.items():
        if "answers" in found:
            print(f"\n== {setup}: answers")
            usable = report_answers(found["answers"]["rows"]) and usable
        if "reads" in found:
            print(f"\n== {setup}: reads")
            usable = report_reads(found["reads"]["runs"]) and usable
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
