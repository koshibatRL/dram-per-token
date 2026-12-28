"""Do the patches change how fast llama-server reads a prompt?

They are made for one token at a time, and a prompt goes through in pieces of up to 512. This lets
llama.cpp b13728 and our version of the server, with all patches and both switches, read the same
prompts of three lengths. The criteria were fixed before the final run; see docs/specs.
"""

import json
import os
import random
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from dram_per_token.awake import BLOCKS, CALM, SPEEDS, Row, clocks, compared, judged, others
from dram_per_token.chain import TABLES
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import STEADY, check_state
from dram_per_token.draws import OURS
from dram_per_token.kernels import Build
from dram_per_token.measure import display_on, is_quiet, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SETUPS, picked
from dram_per_token.moe_time import middle
from dram_per_token.server import BUILDS, PLAIN, load_of

PATCHED = "with the patches"
VERSIONS: dict[str, Build] = {PLAIN: BUILDS[PLAIN], PATCHED: OURS}
LENGTHS = (128, 512, 2048)
SCRIPT = ROOT / "src" / "server_reads.py"
OUT = ROOT / "results" / "reads.json"


def session(setup: str, name: str, block: int) -> Row:
    """What one start of the server took for the prompts of this block."""
    table = TABLES / f"{setup}.gguf" if name == PATCHED else None
    load = load_of(VERSIONS[name], setup, "answers", table, str(SCRIPT), str(block))
    before, start = clocks(), time.monotonic()
    done = subprocess.run(load, check=True, capture_output=True, text=True)
    elsewhere = others(before, clocks(), os.getpid()) / (time.monotonic() - start)
    return {"reads": json.loads(done.stdout), "other_cores": elsewhere}


def collect(setup: str, saved: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    for block in range(BLOCKS):
        for name in rng.sample(list(VERSIONS), len(VERSIONS)):
            for _ in range(MAX_SESSIONS):
                state = check_state()
                wait_until_quiet()
                row = session(setup, name, block)
                quiet = is_quiet() and row["other_cores"] <= CALM
                about = {"version": name, "block": block, "valid": quiet}
                saved.append(row | about | {"at": state["measured_at"]})
                save()
                if quiet:
                    break
            else:
                raise RuntimeError("other programs kept the computer busy")


def ms(length: int, row: Row) -> float:
    """Per token, for all prompts of this length together."""
    mine = [read for read in row["reads"] if read["tokens"] == length]
    return float(sum(read["ms"] for read in mine) / sum(read["tokens"] for read in mine))


def report(rows: Sequence[Row]) -> bool:
    found: Mapping[str, list[Row]] = {
        name: sorted(
            (r for r in rows if r["valid"] and r["version"] == name), key=lambda r: int(r["block"])
        )
        for name in VERSIONS
    }
    if any([row["block"] for row in each] != list(range(BLOCKS)) for each in found.values()):
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    usable = True
    for length in LENGTHS:
        per = partial(ms, length)
        first, second = (
            sum(map(per, half))
            for half in (found[PLAIN][: BLOCKS // 2], found[PLAIN][BLOCKS // 2 :])
        )
        change = second / first - 1
        speeds = [f"{1e3 / middle([per(r) for r in each]):5.0f}" for each in found.values()]
        print(f"{length:5d} tokens: {' -> '.join(speeds)} tokens/s, ", end="")
        print("speed " + judged(compared(per, found[PLAIN], found[PATCHED]), SPEEDS), end="")
        saved = [length * (per(a) - per(b)) for a, b in zip(*found.values(), strict=True)]
        print(f"; {middle(saved):.1f} ms less per prompt", end="")
        print(f"; {PLAIN}, second half against the first: {change:+.1%}")
        if abs(change) > STEADY:
            print("INVALID: the computer changed during the run")
            usable = False
    return usable


def main() -> int:
    (setups,) = picked(SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    with display_on():
        for setup in setups:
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
