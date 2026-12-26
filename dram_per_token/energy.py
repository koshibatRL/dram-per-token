"""Does drafting save energy? Reads the Mac's power sensors while whole answers are generated.

The same half of the prompts is answered with and without drafts, for a model in 8 and in 4 bits.
The criteria were fixed before the first run; see docs/specs.
"""

import csv
import json
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dram_per_token.bits import BITS
from dram_per_token.counters import ROOT, record
from dram_per_token.environment import describe
from dram_per_token.limits import ENVIRONMENT
from dram_per_token.measure import (
    MAX_OTHER_BYTES_PER_S,
    Ratio,
    ask,
    load_program,
    ratio,
    wait_until_quiet,
)
from dram_per_token.speculative import command

DRAFTS = (0, 2)
HALVES = (0, 1)
REPEATS = 3
SETTLE_NS = 2_000_000_000  # the sensors lag by about a second
PAUSE_S = 3
IDLE_S = 10
WHOLE = "PSTR"  # watts drawn by the whole computer
# An undocumented sensor. Over six loads, on the CPU and on the GPU, it was proportional to the
# DRAM traffic: 0.030 W for every GB/s, R^2 = 0.997; see docs/research.
MEMORY = "PZD1"
METERS = {"whole_w": "whole computer", "gpu_w": "GPU", "dram_w": "DRAM sensor"}

Row = Mapping[str, float]


@contextmanager
def watch_power() -> Iterator[list[Row]]:
    """The sensor readings taken during the block; filled in when it ends."""
    rows: list[Row] = []
    process = subprocess.Popen([str(ROOT / "build" / "power")], stdout=subprocess.PIPE, text=True)
    try:
        yield rows
    finally:
        process.terminate()
        text, _ = process.communicate()
        whole_lines = text[: text.rfind("\n") + 1].splitlines()
        rows += [{k: float(v) for k, v in row.items()} for row in csv.DictReader(whole_lines)]


def summarize(rows: Sequence[Row], start_ns: int, end_ns: int) -> dict[str, float]:
    """Mean watts in the window. The GPU has an energy counter, the others are sensors."""
    kept = [row for row in rows if start_ns <= row["t_ns"] <= end_ns]
    seconds = (kept[-1]["t_ns"] - kept[0]["t_ns"]) / 1e9
    return {
        "whole_w": statistics.mean(row[WHOLE] for row in kept),
        "dram_w": statistics.mean(row[MEMORY] for row in kept),
        "gpu_w": (kept[-1]["gpu_nj"] - kept[0]["gpu_nj"]) / 1e9 / seconds,
    }


def joules(run: Mapping[str, Any], meter: str) -> float:
    return float(run[meter] * run["seconds"] / run["tokens"])


def judge_energy(found: Ratio) -> str:
    if found.high < 1:
        return "LESS ENERGY"
    return "MORE ENERGY" if found.low > 1 else "UNDECIDED"


def name_of(bits: int, drafts: int, half: int) -> str:
    return f"{bits} bits, {drafts} drafts, half {half}"


def collect() -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(0)
    runs: dict[str, list[dict[str, Any]]] = {}

    def add(name: str, answer: Mapping[str, Any], rows: Sequence[Row], other: float) -> None:
        start, end = int(answer["t0_ns"]), int(answer["t1_ns"])
        found = summarize(rows, start + SETTLE_NS, end)
        extra = {"seconds": (end - start) / 1e9, "tokens": answer["sweeps"], "other_gb_s": other}
        runs.setdefault(name, []).append(found | extra)

    with load_program(command(ENVIRONMENT, 8)) as eight:
        assert eight.stdout is not None
        eight.stdout.readline()  # load the models one after the other: together they need more
        with load_program(command(ENVIRONMENT, 4)) as four:
            assert four.stdout is not None
            four.stdout.readline()
            models = {8: eight, 4: four}
            for _ in range(REPEATS):
                for half in rng.sample(HALVES, 2):
                    kinds = [(bits, drafts) for bits in BITS for drafts in DRAFTS]
                    for kind in rng.sample([*kinds, None], len(kinds) + 1):
                        wait_until_quiet()
                        time.sleep(PAUSE_S)
                        with record(20) as recording, watch_power() as rows:
                            if kind is None:
                                name = "idle"
                                answer = ask(eight, "idle 0", IDLE_S * 1000) | {"sweeps": 1}
                            else:
                                name = name_of(*kind, half)
                                answer = ask(models[kind[0]], f"e{kind[1]} {half}")
                        window = [(int(answer["t0_ns"]), int(answer["t1_ns"]))]
                        total, gpu = (
                            sum(recording.log.rate(f"{who}_{way}", window) for way in ("rd", "wr"))
                            for who in ("total", "gpu")
                        )
                        add(name, answer, rows, (total - gpu) / 1e9)
    return runs


def report(runs: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    idle = statistics.median(run["whole_w"] for run in runs["idle"])
    print(f"idle: {idle:.1f} W for the whole computer")
    print("joules per token, and the mean watts")
    print("bits  drafts  ms/token" + "".join(f"{name:>22s}" for name in METERS.values()))
    for bits in BITS:
        by_drafts = {
            drafts: [run for half in HALVES for run in runs[name_of(bits, drafts, half)]]
            for drafts in DRAFTS
        }
        for drafts, found in by_drafts.items():
            ms = statistics.median(run["seconds"] / run["tokens"] * 1e3 for run in found)
            cells = [
                f"{statistics.median(joules(run, meter) for run in found):.3f}"
                f" ({statistics.median(run[meter] for run in found):.1f} W)"
                for meter in METERS
            ]
            print(f"{bits:4d}  {drafts:6d}  {ms:8.2f}" + "".join(f"{cell:>22s}" for cell in cells))
        for meter, name in METERS.items():
            pairs = zip(by_drafts[2], by_drafts[0], strict=True)  # same prompts, same repeat
            change = ratio([joules(a, meter) / joules(b, meter) for a, b in pairs], [1.0])
            print(f"      {name}: with 2 drafts {change} {judge_energy(change)}")


def main() -> int:
    environment = describe()
    runs = collect()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "energy.json"
    out.write_text(json.dumps({"environment": environment, "runs": runs}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    worst = max(run["other_gb_s"] for found in runs.values() for run in found)
    print(f"other programs moved at most {worst:.1f} GB/s")
    report(runs)
    if worst * 1e9 > MAX_OTHER_BYTES_PER_S:
        print("INVALID: other programs were busy")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
