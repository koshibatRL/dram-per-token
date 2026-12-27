"""Does the GPU answer sooner if the CPU stays awake while it waits, and what does that cost?

llama.cpp lets the CPU sleep until the GPU has finished. src/llama_awake_b13728.patch adds a
setting that keeps one core awake instead. This compares the same program with and without the
setting: llama.cpp as published, and with our kernels, without drafts and with three.
  answers  lets the server answer everyday texts, and records the power of the computer
  steps    runs single steps, and records the time of the GPU and the bytes read from DRAM
The criteria were fixed before the final run; see docs/specs.
"""

import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.draft_models import FILES
from dram_per_token.draft_texts import OUT as COUNTED
from dram_per_token.draft_texts import STEADY, check_state
from dram_per_token.energy import SETTLE_NS, summarize, watch_power
from dram_per_token.kernels import Build, collect_steps, report_steps
from dram_per_token.kernels_new import FOLDER, PROGRAMS
from dram_per_token.measure import Ratio, ask, display_on, is_quiet, load_program, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SERVER, SETUPS, command, picked
from dram_per_token.moe_time import middle, verdict

SETTING = "GGML_METAL_WAIT_AWAKE=1"
PUBLISHED = FOLDER / "llama.cpp-b13728-awake" / "build" / "bin"
OURS = FOLDER / "llama.cpp-b13728-all" / "build" / "bin"
BLOCKS = 8  # each starts every version once, in random order, with the same texts
IN_BLOCK = 2  # texts
TOKENS = 512  # of every answer
T = 2.3646  # Student's t, 95%, for the BLOCKS - 1 degrees of freedom
CALM = 0.5  # CPU cores that other programs may use on average, or the session is repeated
LITTLE = (0.98, 1.02)  # an interval inside means that the setting changes little
SPEEDS = ("SLOWER", "UNDECIDED", "FASTER")
ENERGY = ("LESS ENERGY", "UNDECIDED", "MORE ENERGY")
OUT = ROOT / "results" / "awake.json"
Row = dict[str, Any]
Clocks = dict[int, tuple[int, float]]  # of every process: its parent, and its CPU seconds so far


@dataclass(frozen=True)
class Version:
    libraries: Path
    drafts: int
    awake: bool = False


ASLEEP = {
    "b13728": Version(PUBLISHED, 0),
    "ours": Version(OURS, 0),
    "ours, 3 drafts": Version(OURS, 3),
}
VERSIONS = ASLEEP | {f"{name}, awake": replace(v, awake=True) for name, v in ASLEEP.items()}
STEPS = {
    "asleep": Build(PUBLISHED, PROGRAMS),
    "awake": Build(PUBLISHED, PROGRAMS, settings=(SETTING,)),
}


def load_of(setup: str, version: Version) -> list[str]:
    model = replace(SETUPS[setup], small=FILES[setup]["4 bits"])
    python, script, _, *options = command(model, version.drafts)
    options[options.index("-c") + 1] = "4096"
    settings = [SETTING] if version.awake else []
    server = str(version.libraries / SERVER.name)
    return ["/usr/bin/env", *settings, python, script, "--wide", server, *options]


def long_texts() -> list[int]:
    """The texts that all models answered with at least TOKENS tokens in draft_texts.py."""
    saved = json.loads(COUNTED.read_text())
    each = [
        {row["number"] for row in saved[setup]["counts"]["rows"] if tokens_of(row) >= TOKENS}
        for setup in SETUPS
    ]
    return sorted(set.intersection(*each))


def tokens_of(row: Row) -> int:
    return sum(map(int, row["steps"]))


def clocks() -> Clocks:
    out = subprocess.run(["/bin/ps", "-Axo", "pid=,ppid=,time="], check=True, capture_output=True)
    found = {}
    for line in out.stdout.decode().splitlines():
        pid, parent, clock = line.split()
        minutes, seconds = clock.split(":")
        found[int(pid)] = (int(parent), int(minutes) * 60 + float(seconds))
    return found


def others(before: Clocks, after: Clocks, root: int) -> float:
    """CPU seconds of programs which `root` did not start, those that are new included."""
    mine = {root}
    while more := {pid for pid, (parent, _) in after.items() if parent in mine} - mine:
        mine |= more
    return sum(
        seconds - (before[pid][1] if pid in before else 0)
        for pid, (_, seconds) in after.items()
        if pid not in mine
    )


def session(setup: str, version: Version, texts: Sequence[int]) -> Row:
    """What one start of the server took for the texts together."""
    with load_program(load_of(setup, version)) as program:
        assert program.stdout is not None
        if not program.stdout.readline():
            raise RuntimeError("the server did not start")
        before = clocks()
        with watch_power() as rows:
            found = [ask(program, f"whole {text}", TOKENS) for text in texts]
        elsewhere = others(before, clocks(), os.getpid())
    start, end = found[0]["t0_ns"], found[-1]["t1_ns"]
    ticks = [answer["cpu"] for answer in found]
    return {
        "ms": sum((x["times"][-1] - x["times"][0]) / 1e6 for x in found),
        "made": sum(x["progress"][-1][0] - x["progress"][0][0] for x in found),
        "tokens": [x["tokens"] for x in found],
        "fast_cores": sum(x["fast_ticks"] for x in ticks) / sum(x["ticks"] for x in ticks),
        "other_cores": elsewhere / ((end - start) / 1e9),
        **summarize(rows, start + SETTLE_NS, end),
    }


def collect_answers(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    texts = rng.sample(long_texts(), BLOCKS * IN_BLOCK)
    for block in range(BLOCKS):
        mine = texts[block * IN_BLOCK : (block + 1) * IN_BLOCK]
        for name in rng.sample(list(VERSIONS), len(VERSIONS)):
            for _ in range(MAX_SESSIONS):
                state = check_state()
                wait_until_quiet()
                row = session(setup, VERSIONS[name], mine)
                quiet = is_quiet() and row["other_cores"] <= CALM
                about = {"version": name, "block": block, "texts": mine, "valid": quiet}
                saved.append(row | about | {"at": state["measured_at"]})
                save()
                if quiet:
                    break
            else:
                raise RuntimeError("other programs kept the computer busy")


def ms(row: Row) -> float:
    return float(row["ms"] / row["made"])


def joules(row: Row) -> float:
    return ms(row) / 1e3 * float(row["whole_w"])


def compared(of: Callable[[Row], float], tops: Sequence[Row], bottoms: Sequence[Row]) -> Ratio:
    """Mean over the blocks of the logarithm of the ratio, with Student's interval."""
    top = {row["block"]: of(row) for row in tops}
    logs = [math.log(top[row["block"]] / of(row)) for row in bottoms]
    middle, around = fmean(logs), T * stdev(logs) / math.sqrt(len(logs))
    return Ratio(math.exp(middle), math.exp(middle - around), math.exp(middle + around))


def judged(found: Ratio, words: tuple[str, str, str]) -> str:
    if LITTLE[0] < found.low and found.high < LITTLE[1]:
        return f"{found} CHANGES LITTLE"
    return f"{found} {verdict(found, (1, 1), words)}"


def report_answers(rows: Sequence[Row]) -> bool:
    found = {name: [r for r in rows if r["valid"] and r["version"] == name] for name in VERSIONS}
    blocks = range(BLOCKS)
    if any(sorted(row["block"] for row in each) != list(blocks) for each in found.values()):
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    print("version                 ms/token  whole W  GPU W  J/token  fast cores  other programs")
    for name, each in found.items():
        print(f"{name:22s}  {middle([ms(r) for r in each]):8.2f}", end="")
        print(f"  {middle([r['whole_w'] for r in each]):7.1f}", end="")
        print(f"  {middle([r['gpu_w'] for r in each]):5.1f}", end="")
        print(f"  {middle([joules(r) for r in each]):7.3f}", end="")
        print(f"  {middle([r['fast_cores'] for r in each]):10.2f}", end="")
        print(f"  {middle([r['other_cores'] for r in each]):5.2f} cores")
    for name in ASLEEP:
        asleep, awake = found[name], found[f"{name}, awake"]
        same = sum(
            a == b
            for one, other in zip(
                *(sorted(x, key=lambda r: int(r["block"])) for x in (asleep, awake)), strict=True
            )
            for a, b in zip(one["tokens"], other["tokens"], strict=True)
        )
        print(f"{name}, awake against asleep:")
        print(f"  speed  {judged(compared(ms, asleep, awake), SPEEDS)}")
        print(f"  energy {judged(compared(joules, awake, asleep), ENERGY)}")
        print(f"  the same tokens for {same} of {BLOCKS * IN_BLOCK} texts")
    for name in list(VERSIONS)[1:]:
        print(f"not judged: speed, {name} / b13728: {compared(ms, found['b13728'], found[name])}")
    half = BLOCKS // 2
    first, second = (
        sum(ms(r) for r in found["b13728"] if (r["block"] >= half) == late)
        for late in (False, True)
    )
    print(f"b13728, second half against the first: {second / first - 1:+.1%}")
    if abs(second / first - 1) > STEADY:
        print("INVALID: the computer changed during the run")
    return abs(second / first - 1) <= STEADY


def main() -> int:
    parts, setups = picked(("answers", "steps"), SETUPS)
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
            if "steps" in parts:
                environment = check_state()
                runs = collect_steps(STEPS, setup)
                mine["steps"] = {"environment": environment, "runs": runs}
                save()
    usable = True
    for setup, found in saved.items():
        if "answers" in found:
            print(f"\n== {setup}: answers")
            usable = report_answers(found["answers"]["rows"]) and usable
        if "steps" in found:
            print(f"\n== {setup}: steps")
            usable = report_steps(STEPS, found["steps"]["runs"]) and usable
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
