"""Does DRAM decide how fast a real mixture-of-experts model answers, with and without drafts?

The test of dram_share.py, applied to whole answers of llama.cpp: four CPU cores read either from
DRAM or from their cache, and the slowdown is compared with that of a plain read loop. The criteria
were fixed before the first run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from dram_per_token.counters import ROOT
from dram_per_token.dram_share import (
    CACHE,
    COMPUTE,
    DRAM,
    LOOP,
    MAX_COMPUTE_SHARE,
    MIN_SLOWDOWN,
    Arms,
    measure,
    share,
    slowdown,
    usable,
    verdict,
)
from dram_per_token.environment import describe
from dram_per_token.measure import Ratio, Run, counted_over_expected, within
from dram_per_token.moe import DRAFTS, KINDS, PROMPTS, SETUPS, command

SETUP = "LFM2.5-8B-A1B"  # the other model leaves no room for the buffers of the CPU cores
EACH = PROMPTS // KINDS
ASKED = [kind * EACH + i for kind in range(KINDS) for i in range(2)]
RUNS = 3  # of every prompt, with the CPU reading from the cache and from DRAM
# After ten seconds of work on the CPU and the GPU, even pure arithmetic slows down. So only a few
# prompts are answered in a row.
AT_ONCE = 4
REST_S = 4


def answers_share(runs: Mapping[str, Arms], draws: int = 4000) -> Ratio:
    """The median slowdown over the prompts, relative to that of the read loop.

    The interval draws whole kinds of prompts, because prompts of a kind behave alike.
    """
    rng = random.Random(0)
    loop = slowdown(runs[LOOP]).value - 1

    def ms(found: Sequence[Run]) -> float:
        return statistics.median(run.sweep_ms for run in found)

    slower = [ms(runs[f"answer {p}"][DRAM]) / ms(runs[f"answer {p}"][CACHE]) for p in ASKED]
    kinds = [slower[i : i + 2] for i in range(0, len(slower), 2)]
    drawn = sorted(
        statistics.median(value for kind in rng.choices(kinds, k=KINDS) for value in kind)
        for _ in range(draws)
    )
    middle, low, high = statistics.median(slower), drawn[draws // 40], drawn[-draws // 40]
    return Ratio(*((value - 1) / loop for value in (middle, low, high)))


def collect(drafts: int, rng: random.Random) -> dict[str, dict[str, list[Run]]]:
    names = [f"answer {prompt}" for prompt in ASKED]
    rng.shuffle(names)
    runs: dict[str, dict[str, list[Run]]] = {}
    load = command(SETUPS[SETUP], drafts)
    for at in range(0, len(names), AT_ONCE):
        for name, arms in measure(load, names[at : at + AT_ONCE], rng, RUNS, REST_S).items():
            for arm, found in arms.items():
                runs.setdefault(name, {CACHE: [], DRAM: []})[arm].extend(found)
    return runs


def problems(runs: Mapping[str, Arms]) -> list[str]:
    wrong = []
    if any(len(found) < RUNS for arms in runs.values() for found in arms.values()):
        wrong.append("too few quiet runs")
    if not all(within(counted_over_expected(found)) for found in runs[LOOP].values()):
        wrong.append("the counted bytes are off")
    if slowdown(runs[LOOP]).low <= MIN_SLOWDOWN:
        wrong.append(f"the read loop slows down only {slowdown(runs[LOOP])}")
    if share(runs[COMPUTE], runs[LOOP]).high >= MAX_COMPUTE_SHARE:
        wrong.append(f"arithmetic slows down as well: {share(runs[COMPUTE], runs[LOOP])}")
    return wrong


def main() -> int:
    environment = describe()
    rng = random.Random(0)
    everything = {drafts: collect(drafts, rng) for drafts in rng.sample(DRAFTS, len(DRAFTS))}
    saved = {
        str(drafts): {
            name: {
                arm: [asdict(r) | {"usable": usable(r, arm)} for r in rs]
                for arm, rs in arms.items()
            }
            for name, arms in runs.items()
        }
        for drafts, runs in everything.items()
    }
    out = ROOT / "results" / "moe_share.json"
    out.write_text(json.dumps({"environment": environment, "runs": saved}) + "\n")
    print(f"{SETUP}; {environment['power']}, display {environment['display']}")
    print("drafts  ms/token  GB/s  share of DRAM")
    status = 0
    for drafts in DRAFTS:
        runs = {
            name: {arm: [r for r in rs if usable(r, arm)] for arm, rs in arms.items()}
            for name, arms in everything[drafts].items()
        }
        if wrong := problems(runs):
            print(f"{drafts:6d}  INVALID: {'; '.join(wrong)}")
            status = 1
            continue
        alone = [run for prompt in ASKED for run in runs[f"answer {prompt}"][CACHE]]
        ms = statistics.median(run.sweep_ms for run in alone)
        speed = statistics.median(run.counted_bytes / run.seconds for run in alone) / 1e9
        found = answers_share(runs)
        print(f"{drafts:6d}  {ms:8.2f}  {speed:4.0f}  {found}: {verdict(found)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
