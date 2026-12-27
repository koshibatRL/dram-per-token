"""Does a draft model pay for a mix of everyday texts, and when?

Drafting pays when a check moves the text forward by enough tokens. How many that takes is a
property of the computer; how many a check brings is one of the text. So this measures two things:
`counts` lets the model answer 224 texts to the end and counts the tokens of every check, which
comes out the same however busy the computer is; `times` measures how long a check and a token
without drafts take, for a few of the texts on a quiet computer. A third version of the server
leaves out work of the draft model that nothing reads. The criteria were fixed before the final run;
see docs/specs.
"""

import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise, permutations
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.draft_models import FILES
from dram_per_token.environment import describe
from dram_per_token.kernels import Build
from dram_per_token.kernels_few import FEW
from dram_per_token.kernels_new import FOLDER, PROGRAMS
from dram_per_token.measure import Ratio, ask, is_quiet, load_program, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SERVER, SETUPS, command, picked
from dram_per_token.moe_time import SPEEDS, middle, verdict

LEAN = Build(FOLDER / "llama.cpp-b13728-draft" / "build" / "bin", PROGRAMS)
VERSIONS = {"none": (FEW, 0), "3 drafts": (FEW, 3), "3 drafts, lean": (LEAN, 3)}
NONE, DRAFTED, LEANER = VERSIONS
LONGEST = 1024  # tokens of an answer when they are counted
TIMED = 512  # and when the time is measured
BLOCKS = 12  # each starts every version once, in one of the six orders
IN_BLOCK = 2  # texts
PROGRAMS_ASKED = 22  # the first texts ask for programs
STEADY = 0.03  # of the time without drafts, between the halves of a run
ALMOST = (0.95, 1.05)  # speeds; an interval inside means that drafting changes little
DRAWS = 4000
EDGES = (0, 64, 256, 512, 1024)
OUT = ROOT / "results" / "draft_texts.json"
Row = dict[str, Any]


def uses() -> list[str]:
    """The kind of use of every text of prompts_wide.txt, in the same order."""
    found, use = [], ""
    for line in (ROOT / "src" / "prompts_wide.txt").read_text().splitlines():
        if line.startswith("# "):
            use = line[2:]
        else:
            found.append(use)
    return found


def check_state() -> dict[str, str]:
    found = describe()
    if found["power"] != "ac" or found["low_power_mode"] != "0" or found["display"] != "on":
        raise SystemExit(f"needs power, no low power mode, and the display on: {found}")
    return found


@contextmanager
def display_on() -> Iterator[None]:
    """The display takes part in what the CPU cores and DRAM do, so it must not change midway."""
    # -d alone did not keep an external display on after -u had ended.
    process = subprocess.Popen(["/usr/bin/caffeinate", "-u", "-d", "-i", "-t", "14400"])
    time.sleep(10)
    try:
        yield
    finally:
        process.terminate()


def load_of(setup: str, version: str) -> list[str]:
    built, drafts = VERSIONS[version]
    model = replace(SETUPS[setup], small=FILES[setup]["4 bits"])
    python, script, _, *options = command(model, drafts)
    options[options.index("-c") + 1] = "4096"
    return [python, script, "--wide", str(built.libraries / SERVER.name), *options]


def moved(progress: Sequence[Sequence[int]], times: Sequence[int], ended: bool) -> Row:
    """The tokens of every check of an answer, and the ms that all of these checks took.

    `progress` has the tokens made and drafted so far when a piece of text arrived, and `times` has
    the ns. The first piece belongs to the prompt. All tokens of a check arrive together, after the
    number of drafted tokens grew. If a limit cut the answer, its last check is not whole.
    """
    last: list[int] = []  # piece of every check
    for piece in range(1, len(progress)):
        if last and progress[piece][1] == progress[last[-1]][1]:
            last[-1] = piece
        else:
            last.append(piece)
    if not ended:
        last.pop()
    ends = [progress[piece][0] for piece in (0, *last)]
    steps = [b - a for a, b in pairwise(ends)]
    if max(steps) > 9:
        raise RuntimeError(f"a check with {max(steps)} tokens")
    return {"steps": "".join(map(str, steps)), "ms": (times[last[-1]] - times[0]) / 1e6}


def answers(load: Sequence[str], drafts: int, texts: Sequence[int], at_most: int) -> Iterator[Row]:
    with load_program(load) as program:
        assert program.stdout is not None
        if not program.stdout.readline():
            raise RuntimeError(f"the server did not start: {' '.join(load)}")
        for text in texts:
            found = ask(program, f"whole {text}", at_most)
            ticks, progress = found["cpu"], found["progress"]
            row: Row = {key: found[key] for key in ("thought", "ended", "tokens")}
            row["number"] = text
            row["fast_cores"] = ticks["fast_ticks"] / ticks["ticks"]
            if drafts:
                row |= moved(progress, found["times"], found["ended"])
                row["checks"] = len(row["steps"])
            else:
                row["ms"] = (found["times"][-1] - found["times"][0]) / 1e6
                row["checks"] = progress[-1][0] - progress[0][0]  # every token is one
            yield row


def count(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    """The version without needless work gives the same tokens as the other one, only sooner."""
    drafts = VERSIONS[LEANER][1]
    for row in answers(load_of(setup, LEANER), drafts, range(len(uses())), LONGEST):
        saved.append({key: row[key] for key in ("number", "steps", "thought", "ended")})
        save()


def measure_times(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    texts = rng.sample(range(len(uses())), BLOCKS * IN_BLOCK)
    orders = list(permutations(VERSIONS))
    orders = [order for _ in range(BLOCKS // len(orders)) for order in rng.sample(orders, 6)]
    for block, order in enumerate(orders):
        mine = texts[block * IN_BLOCK : (block + 1) * IN_BLOCK]
        for version in order:
            for _ in range(MAX_SESSIONS):
                state = check_state()
                wait_until_quiet()
                drafts = VERSIONS[version][1]
                rows = list(answers(load_of(setup, version), drafts, mine, TIMED))
                quiet = is_quiet()
                about = {"version": version, "block": block, "valid": quiet}
                saved += [row | about | {"at": state["measured_at"]} for row in rows]
                save()
                if quiet:
                    break
            else:
                raise RuntimeError("other programs kept the memory busy")


def between(value: Callable[[random.Random | None], float]) -> Ratio:
    """A value of everything measured; the interval draws the texts and the blocks anew."""
    rng = random.Random(0)
    drawn = sorted(value(rng) for _ in range(DRAWS))
    return Ratio(value(None), drawn[int(DRAWS * 0.025)], drawn[int(DRAWS * 0.975)])


def part(steps: str, begin: int, end: int) -> tuple[int, int]:
    """Tokens and number of the checks that begin with token `begin` or later, but before `end`."""
    at = tokens = checks = 0
    for step in map(int, steps):
        if begin <= at < end:
            tokens, checks = tokens + step, checks + 1
        at += step
    return tokens, checks


def forward(parts: Iterable[tuple[int, int]]) -> float:
    """Tokens per check."""
    found = list(parts)
    return sum(tokens for tokens, _ in found) / max(1, sum(checks for _, checks in found))


class Times:
    """What the timed answers took."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.valid = [row for row in rows if row["valid"]]
        measured = {(row["version"], row["block"]) for row in self.valid}
        self.complete = len(measured) == len(VERSIONS) * BLOCKS

    def ms(self, version: str, blocks: Sequence[int] = range(BLOCKS)) -> float:
        """Per check, which is one token without drafts."""
        found: dict[int, list[float]] = {block: [0.0, 0.0] for block in blocks}
        for row in self.valid:
            if row["version"] == version and row["block"] in found:
                found[row["block"]][0] += row["ms"]
                found[row["block"]][1] += row["checks"]
        return sum(found[b][0] for b in blocks) / sum(found[b][1] for b in blocks)

    def spread(self, version: str) -> float:
        each: list[float] = [x["ms"] / x["checks"] for x in self.valid if x["version"] == version]
        return statistics.stdev(each) / statistics.mean(each)

    def cores(self, version: str) -> float:
        return middle([x["fast_cores"] for x in self.valid if x["version"] == version])

    def same_tokens(self, one: str, other: str) -> tuple[int, int]:
        texts: dict[int, dict[str, list[int]]] = {}
        for row in self.valid:
            texts.setdefault(row["number"], {})[row["version"]] = row["tokens"]
        return sum(each[one] == each[other] for each in texts.values()), len(texts)


def report(counts: Sequence[Row], times: Times) -> bool:
    kinds = uses()
    if len(counts) < len(kinds) or not times.complete:
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    groups = [[t for t, use in enumerate(kinds) if use == kind] for kind in dict.fromkeys(kinds)]
    whole = [part(row["steps"], 0, LONGEST) for row in counts]

    def texts(rng: random.Random | None) -> list[int]:
        return [t for group in groups for t in (rng.choices(group, k=len(group)) if rng else group)]

    def blocks(rng: random.Random | None) -> Sequence[int]:
        return rng.choices(range(BLOCKS), k=BLOCKS) if rng else range(BLOCKS)

    print("version         ms/check  spread of the texts  on fast cores")
    for version in VERSIONS:
        print(f"{version:14s}  {times.ms(version):8.2f}  {times.spread(version):19.1%}", end="")
        print(f"  {times.cores(version):13.2f}")
    steps = between(lambda rng: forward(whole[t] for t in texts(rng)))
    tokens = sum(n for n, _ in whole)
    print(f"{len(counts)} answers, {tokens} tokens, tokens per check: {steps}")
    print(f"  ended by themselves: {sum(row['ended'] for row in counts)}")
    for new in (DRAFTED, LEANER):

        def pays(rng: random.Random | None, new: str = new) -> float:
            drawn = blocks(rng)
            return times.ms(new, drawn) / times.ms(NONE, drawn)

        def speed(rng: random.Random | None, new: str = new) -> float:
            return forward(whole[t] for t in texts(rng)) / pays(rng, new)

        def faster(rng: random.Random | None, new: str = new) -> float:
            needed, drawn = pays(rng, new), texts(rng)
            return sum(forward([whole[t]]) > needed for t in drawn) / len(drawn)

        found, needed = between(speed), pays(None)
        print(f"\n{new}: pays from {between(pays)} tokens per check")
        print(f"  speed against none, all answers: {found} {verdict(found, (1, 1), SPEEDS)}")
        if found.low > ALMOST[0] and found.high < ALMOST[1]:
            print("  ALMOST THE SAME")
        print(f"  faster for {between(faster)} of the texts")
        chosen = sum(min(n, checks * needed) for n, checks in whole)  # in tokens without drafts
        print(f"  if drafts were made only for the texts where they pay: {tokens / chosen:.3f}")
        print("  speed by use:")
        for kind, group in zip(dict.fromkeys(kinds), groups, strict=True):
            print(
                f"    {kind:27s} {len(group):3d}  {forward(whole[t] for t in group) / needed:.3f}"
            )
        programs = forward(whole[t] for t in range(PROGRAMS_ASKED))
        others = forward(whole[t] for t in groups[0][PROGRAMS_ASKED:])
        print(f"    of generation, programs {programs / needed:.3f}, others {others / needed:.3f}")
        print("  speed by place in the answer:")
        for begin, end in pairwise(EDGES):
            here = forward(part(row["steps"], begin, end) for row in counts)
            print(f"    tokens {begin + 1:4d}-{end:4d} {here / needed:.3f}")
        ends = [row["thought"] or LONGEST for row in counts]
        each = list(zip(counts, ends, strict=True))
        thinking = forward(part(row["steps"], 0, end) for row, end in each)
        after = forward(part(row["steps"], end, LONGEST) for row, end in each)
        print(f"    thinking {thinking / needed:.3f}, after it {after / needed:.3f}")

    def leaner(rng: random.Random | None) -> float:
        drawn = blocks(rng)
        return times.ms(DRAFTED, drawn) / times.ms(LEANER, drawn)

    lean = between(leaner)
    print(f"\n{LEANER} / {DRAFTED}, speed of a check: {lean} {verdict(lean, (1, 1), SPEEDS)}")
    print("  the same tokens for {} of {}".format(*times.same_tokens(DRAFTED, LEANER)))
    half = BLOCKS // 2
    change = times.ms(NONE, range(half, BLOCKS)) / times.ms(NONE, range(half)) - 1
    print(f"time without drafts, second half against the first: {change:+.1%}")
    if abs(change) > STEADY:
        print("INVALID: the computer changed during the run")
    return abs(change) <= STEADY


def main() -> int:
    parts, setups = picked(("counts", "times"), SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    for setup in setups:
        mine = saved.setdefault(setup, {})
        for each in parts:
            if each in mine:
                mine.setdefault("earlier", []).append(mine.pop(each))
        if "counts" in parts:
            counted: list[Row] = []
            mine["counts"] = {"environment": describe(), "rows": counted}
            count(setup, counted, save)
        if "times" in parts:
            with display_on():
                rows: list[Row] = []
                mine["times"] = {"environment": check_state(), "rows": rows}
                measure_times(setup, rows, save)
    usable = True
    for setup, found in saved.items():
        if "counts" in found and "times" in found:
            print(f"\n== {setup}")
            usable = report(found["counts"]["rows"], Times(found["times"]["rows"])) and usable
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
