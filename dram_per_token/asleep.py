"""Why does the GPU work faster while a CPU core stays awake?

The idea: what a core has just written for the GPU, such as the commands, still lies in the caches
of that core, and the GPU has to wait when it reads it from there, longer while the core sleeps. A
changed copy of our server, not for use, writes the commands for eight tokens at once and then
draws by lot what the CPU does while the GPU works; see src/llama_asleep_b13728.patch. The criteria
were fixed before the final run; see docs/specs.
"""

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, NamedTuple

from dram_per_token.awake import BLOCKS, CALM, Row, T, clocks, others
from dram_per_token.chain import TABLES
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state
from dram_per_token.draws import OURS
from dram_per_token.kernels_new import FOLDER
from dram_per_token.measure import display_on, is_quiet, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SETUPS, picked
from dram_per_token.server import load_of

WAYS = ("asleep", "awake", "after", "before", "other", "busy")
ASLEEP, AWAKE, AFTER, BEFORE, OTHER, BUSY = WAYS
MEANING = {
    ASLEEP: "the CPU sleeps",
    AWAKE: "a fast core stays awake",
    AFTER: "the core reads 96 MB after it wrote the commands, then sleeps",
    BEFORE: "the core reads 96 MB before it writes the commands, then sleeps",
    OTHER: "a slow core reads 96 MB after a fast one wrote the commands",
    BUSY: "the core works as long as in `after`, but reads nothing, then sleeps",
}
CHAIN = 8  # tokens
SETTLED = slice(2, CHAIN)  # tokens 3 to 8: by then, all the reading is over
LAST = slice(6, CHAIN)
CLUSTER = 3  # fast cores that share a cache; their numbers follow those of the 4 slow ones
WRITTEN = 3072  # tokens of one start of the server
NEAR = 20  # chains on each side that tell how long a chain takes at this place
FIRST = 3  # chains of a start that do not count
FEW = 5  # chains of a start, too few for a number
EFFECT = 0.02  # so much faster must an awake core make the GPU, or there is nothing to explain
MOST, HALF, NONE = 0.7, 0.5, 0.2  # shares of the effect of an awake core; see judge()
BUILD = replace(OURS, libraries=FOLDER / "llama.cpp-b13728-asleep" / "build" / "bin")
SCRIPT = ROOT / "src" / "server_asleep.py"
OUT = ROOT / "results" / "asleep.json"
Range = tuple[float, float, float]  # mean, low, high


class Chain(NamedTuple):
    way: str
    earlier: str  # the way of the chain before
    writer: int  # the core that wrote the commands
    helper: int  # the core that stayed awake, or read
    took: list[int]  # microseconds of GPU time for every token


def parse(lines: Iterable[str]) -> list[Chain]:
    """The file has the times of the GPU for a chain, and then a line with the way it was done.

    While the server still makes its graphs, it waits for the GPU within a chain. Then the line has
    fewer times, and the chain does not count.
    """
    found: list[tuple[list[str], list[float]]] = []
    times = ""
    for line in lines:
        words = line.split()
        if words[0] in WAYS:
            found.append((words, [float(x) for x in times.split()]))
        times = line
    buffers = max(len(times) for _, times in found) - 1
    if buffers % CHAIN:
        raise RuntimeError(f"{buffers} command buffers for {CHAIN} tokens")
    chains = []
    for ((earlier, *_), _), ((way, writer, helper), (start, *ends)) in pairwise(found):
        if len(ends) == buffers:
            last = [start, *ends[buffers // CHAIN - 1 :: buffers // CHAIN]]
            took = [round((b - a) * 1e6) for a, b in pairwise(last)]
            chains.append(Chain(way, earlier, int(writer), int(helper), took))
    return chains[FIRST:]


def session(setup: str, block: int) -> Row:
    """One start of the server."""
    with tempfile.TemporaryDirectory() as folder:
        notes = Path(folder) / "chains.txt"
        settings = ("LLAMA_STAGES=1", f"LLAMA_CHAIN_LOT={notes}", f"LLAMA_CHAIN_SEED={block + 1}")
        script = (str(SCRIPT), str(block), str(WRITTEN))
        table = TABLES / f"{setup}.gguf"
        load = load_of(replace(BUILD, settings=settings), setup, "answers", table, *script)
        before, start = clocks(), time.monotonic()
        subprocess.run(load, check=True, capture_output=True)
        elsewhere = others(before, clocks(), os.getpid()) / (time.monotonic() - start)
        return {"chains": parse(notes.read_text().splitlines()), "other_cores": elsewhere}


def collect(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    for block in range(BLOCKS):
        for _ in range(MAX_SESSIONS):
            state = check_state()
            wait_until_quiet()
            row = session(setup, block)
            quiet = is_quiet() and row["other_cores"] <= CALM
            saved.append(row | {"block": block, "valid": quiet, "at": state["measured_at"]})
            save()
            if quiet:
                break
        else:
            raise RuntimeError("other programs kept the computer busy")


def saved_time(chains: Sequence[Chain], tokens: slice = SETTLED) -> dict[str, float]:
    """How much less GPU time these tokens take in every way than with the CPU asleep.

    Later tokens take longer, so every chain is compared with the middle one of its neighbors,
    after what their ways bring is taken out.
    """
    times = [sum(chain.took[tokens]) for chain in chains]
    of = dict.fromkeys(WAYS, 1.0)
    for _ in range(4):
        level = [time / of[chain.way] for chain, time in zip(chains, times, strict=True)]
        near = [median(level[max(0, i - NEAR) : i + NEAR + 1]) for i in range(len(level))]
        of = {
            way: median(
                time / n
                for chain, time, n in zip(chains, times, near, strict=True)
                if chain.way == way
            )
            for way in WAYS
        }
    return {way: 1 - of[way] / of[ASLEEP] for way in WAYS}


def interval(values: Sequence[float]) -> Range:
    """Mean over the starts of the server, with Student's interval."""
    middle, around = fmean(values), T * stdev(values) / math.sqrt(len(values))
    return middle, middle - around, middle + around


def shown(found: Range) -> str:
    return "{:.2f} ({:.2f} to {:.2f})".format(*found)


def judge(shares: Mapping[str, Range]) -> str:
    """What the shares of the effect of an awake core say about the idea."""
    _, low, high = shares[AFTER]
    still = (shares[OTHER], shares[BUSY])
    nothing = all(x[1] > -NONE and x[2] < NONE for x in still)
    if low > MOST and shares[BEFORE][2] < HALF and nothing:
        return "IN THE CACHES"
    if high < 1 - MOST or any(x[1] > HALF for x in still):
        return "NOT IN THE CACHES"
    return "UNDECIDED"


def report_aside(starts: Sequence[Sequence[Chain]]) -> None:
    """Without criteria."""
    late = [saved_time(chains, LAST) for chains in starts]
    print("aside: `after` at tokens 7 and 8:", shown(interval([x[AFTER] / x[AWAKE] for x in late])))
    calm = [saved_time([c for c in each if c.earlier not in (AFTER, BEFORE)]) for each in starts]
    for way in (AFTER, BEFORE, OTHER, BUSY):
        share = shown(interval([x[way] / x[AWAKE] for x in calm]))
        print(f"aside: `{way}`, if the chain before read nothing: {share}")
    for near, words in ((True, "same"), (False, "other")):
        some = [
            [c for c in each if c.way != AWAKE or near == (cluster(c.writer) == cluster(c.helper))]
            for each in starts
        ]
        counts = [sum(c.way == AWAKE for c in each) for each in some]
        print(f"aside: awake in the {words} cluster as the writer: {sum(counts)} chains", end="")
        if min(counts) < FEW:
            print(", too few to say")
        else:
            middle, low, high = interval([saved_time(each)[AWAKE] for each in some])
            print(f", {-middle:+.1%} ({-high:+.1%} to {-low:+.1%})")


def cluster(core: int) -> int:
    return (core - 4) // CLUSTER


def report(rows: Sequence[Row]) -> bool:
    kept = [row for row in rows if row["valid"]]
    if sorted(row["block"] for row in kept) != list(range(BLOCKS)):
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    starts = [[Chain(*chain) for chain in row["chains"]] for row in kept]
    print("GPU time against a sleeping CPU, tokens 1 to 8, and tokens 3 to 8 together")
    saved = [saved_time(chains) for chains in starts]
    single = [[saved_time(each, slice(k, k + 1)) for each in starts] for k in range(CHAIN)]
    for way in WAYS[1:]:
        middle, low, high = interval([each[way] for each in saved])
        print(f"  {way:7s}", " ".join(f"{-fmean(x[way] for x in k):+6.1%}" for k in single), end="")
        print(f"  | {-middle:+.1%} ({-high:+.1%} to {-low:+.1%})  {MEANING[way]}")
    if interval([each[AWAKE] for each in saved])[1] < EFFECT:
        print("INVALID: an awake core brings too little to explain")
        return False
    print("shares of the effect of an awake core")
    parts = [{way: each[way] / each[AWAKE] for way in WAYS} for each in saved]
    shares = {way: interval([each[way] for each in parts]) for way in WAYS[2:]}
    for way, share in shares.items():
        print(f"  {way:7s} {shown(share)}")
    commands = interval([each[AFTER] - each[BEFORE] for each in parts])
    print(f"  after - before {shown(commands)}: written together with the commands", end="")
    print(", MORE THAN HALF" if commands[1] > HALF else "")
    report_aside(starts)
    print(judge(shares))
    return True


def main() -> int:
    (setups,) = picked(SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    with display_on():
        for setup in random.sample(setups, len(setups)):
            mine = saved.setdefault(setup, {})
            if "rows" in mine:
                mine.setdefault("earlier", []).append(
                    {key: mine.pop(key) for key in ("environment", "rows")}
                )
            rows: list[Row] = []
            mine |= {"environment": check_state(), "rows": rows}
            collect(setup, rows, save)
    usable = True
    for setup, found in saved.items():
        print(f"\n== {setup}")
        usable = report(found["rows"]) and usable
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
