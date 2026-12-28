"""Is llama-server faster if it writes eight tokens in a row, and does it still answer the same?

A server has to do more than src/chain_load.cpp: an answer can end within the eight tokens, the next
request builds on what the memory holds then, and many settings do not allow it at all.
src/llama_server_b13728.patch takes care of that. This compares three versions of the server:
  answers  writes long answers to everyday texts and short ones to small questions
  same     holds conversations that end or change an answer in many ways, also with a table that
           misses many words, and also past the end of the context
The criteria were fixed before the final run; see docs/specs.
"""

import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from dram_per_token.awake import (
    BLOCKS,
    CALM,
    ENERGY,
    IN_BLOCK,
    SPEEDS,
    TOKENS,
    Row,
    clocks,
    compared,
    joules,
    judged,
    long_texts,
    ms,
    others,
)
from dram_per_token.chain import CHAIN, SEEN, TABLES, is_steady
from dram_per_token.chain import texts as chain_texts
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state, uses
from dram_per_token.energy import SETTLE_NS, summarize, watch_power
from dram_per_token.kernels import Build
from dram_per_token.kernels_new import FOLDER
from dram_per_token.measure import ask, display_on, is_quiet, load_program, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SERVER, SETUPS, command, picked
from dram_per_token.moe_time import middle
from dram_per_token.stages import STAGED
from dram_per_token.stages import texts as stages_texts

PLAIN, ONE, ROW = "b13728", "one at a time", "eight in a row"
OURS = FOLDER / "llama.cpp-b13728-server" / "build" / "bin"
BUILDS = {
    PLAIN: Build(FOLDER / "llama.cpp-b13728" / "build" / "bin"),
    ONE: Build(OURS, settings=STAGED.settings),
    ROW: Build(OURS, settings=STAGED.settings),
}
SHORT = 6  # questions in each block
WHOLE, DAMAGED = "table", "damaged table"
UNKNOWN = 100  # the damaged table never proposes one word in so many
CONTEXT = {
    "answers": ["-c", "4096"],
    "same": ["-c", "1024"],  # full before a story ends
    "shift": ["-c", "512", "--context-shift"],  # makes room again and again
}
LOGGED = re.compile(r"(\d+) chains of \d+ tokens, the table missed (\d+) tokens")
OUT = ROOT / "results" / "server.json"


def texts() -> list[int]:
    """Long texts that neither the table, nor a trial, nor an earlier final run has seen."""
    seen = {*SEEN, *chain_texts(), *stages_texts()}
    left = [text for text in long_texts() if text % 2 == 0 and text not in seen]
    return random.Random(0).sample(left, BLOCKS * IN_BLOCK)


def questions() -> list[int]:
    """The numbers of all short questions, which follow the long texts, in random order."""
    count = len((ROOT / "src" / "prompts_short.txt").read_text().splitlines())
    first = len(uses())
    return random.Random(0).sample(range(first, first + count), BLOCKS * SHORT)


def load_of(build: Build, setup: str, part: str, table: Path | None, *script: str) -> list[str]:
    """How to start a server. `script` drives it: a program and its first arguments."""
    python, _, _, *options = command(SETUPS[setup], 0)
    at = options.index("-c")
    options[at : at + 2] = CONTEXT[part]
    if table:
        options += ["--chain", str(CHAIN), "--chain-table", str(table)]
    server = str(build.libraries / SERVER.name)
    return ["/usr/bin/env", *build.settings, python, *script, server, *options]


def session(load: Sequence[str], long: Sequence[int], short: Sequence[int]) -> Row:
    """What one start of the server took for the texts, and then for the questions."""
    with load_program(load) as program:
        assert program.stdout is not None
        if not program.stdout.readline():
            raise RuntimeError(f"the server did not start: {' '.join(load)}")
        before = clocks()
        with watch_power() as rows:
            found = [ask(program, f"whole {text}", TOKENS) for text in long]
        brief = [ask(program, f"whole {text}", TOKENS) for text in short]
        after = ask(program, f"whole {short[0]}", 2)  # has to wait until the server is done
        elsewhere = others(before, clocks(), os.getpid())
    start, end = found[0]["t0_ns"], found[-1]["t1_ns"]
    return {
        "ms": sum((x["t1_ns"] - x["t0_ns"]) / 1e6 for x in found),
        "made": sum(x["progress"][-1][0] - x["progress"][0][0] for x in found),
        "tokens": [x["tokens"] for x in found],
        "short_ms": (after["t0_ns"] - brief[0]["asked_ns"]) / 1e6,
        "short_tokens": [x["tokens"] for x in brief],
        "peak_mb": brief[-1]["peak_bytes"] / 1e6,
        "other_cores": elsewhere / ((brief[-1]["done_ns"] - start) / 1e9),
        **summarize(rows, start + SETTLE_NS, end),
    }


def collect_answers(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    script = (str(ROOT / "src" / "llama_load.py"), "--wide")
    long, short = texts(), questions()
    for block in range(BLOCKS):
        mine = long[block * IN_BLOCK : (block + 1) * IN_BLOCK]
        small = short[block * SHORT : (block + 1) * SHORT]
        for name in rng.sample(list(BUILDS), len(BUILDS)):
            table = TABLES / f"{setup}.gguf" if name == ROW else None
            load = load_of(BUILDS[name], setup, "answers", table, *script)
            for _ in range(MAX_SESSIONS):
                state = check_state()
                wait_until_quiet()
                row = session(load, mine, small)
                quiet = is_quiet() and row["other_cores"] <= CALM
                about = {"version": name, "block": block, "texts": mine, "questions": small}
                saved.append(row | about | {"valid": quiet, "at": state["measured_at"]})
                save()
                if quiet:
                    break
            else:
                raise RuntimeError("other programs kept the computer busy")


def damage(table: Path, copy: Path) -> None:
    """The last tensor has a scale and a bias for each word. A low bias keeps a word away."""
    shutil.copyfile(table, copy)
    with copy.open("r+b") as file:
        size = table.stat().st_size
        for bias in range(size - 4 * (2 * UNKNOWN - 1), size - (1 << 20), -4 * 2 * UNKNOWN):
            file.seek(bias)
            file.write(struct.pack("<f", -1e9))


def collect_same(setup: str) -> dict[str, Any]:
    """What each version says, and how often it wrote in a row and had to correct the table."""
    found: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as folder:
        damaged, log = Path(folder) / "damaged.gguf", Path(folder) / "log"
        table = TABLES / f"{setup}.gguf"
        damage(table, damaged)
        for name, file in {ONE: None, WHOLE: table, DAMAGED: damaged}.items():
            found[name] = {"said": {}, "chains": 0, "missed": 0}
            for part in ("same", "shift"):
                script = str(ROOT / "src" / "server_answers.py")
                load = load_of(BUILDS[ROW], setup, part, file, script, str(log))
                said = subprocess.run(load, check=True, capture_output=True, text=True).stdout
                found[name]["said"] |= json.loads(said)
                if counts := LOGGED.search(log.read_text(errors="replace")):
                    found[name]["chains"] += int(counts[1])
                    found[name]["missed"] += int(counts[2])
    return found


def short_ms(row: Row) -> float:
    return float(row["short_ms"])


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
    print("version         ms/token  whole W  J/token  ms for a question  its tokens  peak MB")
    for name, each in found.items():
        asked = [len(tokens) for row in each for tokens in row["short_tokens"]]
        print(f"{name:14s}  {middle([ms(r) for r in each]):8.2f}", end="")
        print(f"  {middle([r['whole_w'] for r in each]):7.1f}", end="")
        print(f"  {middle([joules(r) for r in each]):7.3f}", end="")
        print(f"  {fmean(map(short_ms, each)) / SHORT:17.0f}  {fmean(asked):10.1f}", end="")
        print(f"  {middle([r['peak_mb'] for r in each]):7.0f}")
    for new, old in ((ROW, ONE), (ROW, PLAIN), (ONE, PLAIN)):
        print(f"{new} / {old}:")
        print(f"  speed      {judged(compared(ms, found[old], found[new]), SPEEDS)}")
        print(f"  energy     {judged(compared(joules, found[new], found[old]), ENERGY)}")
        print(f"  questions  {judged(compared(short_ms, found[old], found[new]), SPEEDS)}")
    for old in (ONE, PLAIN):
        for kind in ("tokens", "short_tokens"):
            pairs = [  # also in runs whose times do not count
                a == b
                for row in rows
                if row["version"] == ROW
                for a, b in zip(row[kind], found[old][row["block"]][kind], strict=True)
            ]
            print(f"{ROW}: the same {kind} as {old} for {sum(pairs)} of {len(pairs)}", end="")
            print("" if old != ONE else " SAME" if all(pairs) else " A MISTAKE")
    return is_steady(PLAIN, found[PLAIN])


def report_same(found: Mapping[str, Any]) -> None:
    one = found[ONE]["said"]
    for name in (WHOLE, DAMAGED):
        said, counts = found[name]["said"], found[name]
        wrong = [what for what in one if said.get(what) != one[what]]
        print(f"{name}: {counts['chains']} times {CHAIN} tokens in a row, ", end="")
        print(f"{counts['missed']} misses, the same for {len(one) - len(wrong)} of {len(one)}")
        enough = counts["chains"] > 0 and (name == WHOLE or counts["missed"] > 0)
        print(" ", f"A MISTAKE: {wrong}" if wrong else "SAME" if enough else "NOT TESTED")


def main() -> int:
    parts, setups = picked(("answers", "same"), SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":"), ensure_ascii=False) + "\n")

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
            if "same" in parts:
                mine["same"] = collect_same(setup)
                save()
    usable = True
    for setup, found in saved.items():
        if "answers" in found:
            print(f"\n== {setup}: answers")
            usable = report_answers(found["answers"]["rows"]) and usable
        if "same" in found:
            print(f"\n== {setup}: conversations")
            report_same(found["same"])
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
