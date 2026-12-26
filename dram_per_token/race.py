"""Record one answer in four ways, for the animation in the README.

The prompt is the one whose times lie closest to the medians over all prompts in results/bits.json,
so the picture shows a typical answer and not the best one.
"""

import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from math import log
from pathlib import Path
from typing import Any

from dram_per_token.bits import BITS, PROMPTS, name_of
from dram_per_token.counters import ROOT, record
from dram_per_token.limits import ENVIRONMENT
from dram_per_token.measure import ask, load_program, wait_until_quiet
from dram_per_token.speculative import command

SHOWN = (0, 2)  # drafts per check
BIN_NS = 4_000_000
INTERVAL_MS = 1

Saved = Mapping[str, Sequence[Mapping[str, Any]]]


def typical_prompt(runs: Saved) -> int:
    """The prompt with the smallest largest distance from the median times, as a factor."""

    def ms(bits: int, drafts: int, prompt: int) -> float:
        found = runs[name_of(bits, drafts, prompt)]
        return float(statistics.median(run["sweep_ms"] for run in found if run["valid"]))

    kinds = [(bits, drafts) for bits in BITS for drafts in SHOWN]
    middle = {kind: statistics.median(ms(*kind, p) for p in range(PROMPTS)) for kind in kinds}
    return min(
        range(PROMPTS),
        key=lambda p: max(abs(log(ms(*kind, p) / middle[kind])) for kind in kinds),
    )


def main() -> int:
    saved = json.loads((ROOT / "results" / "bits.json").read_text())["runs"]
    prompt = typical_prompt(saved)
    lanes = []
    for bits in BITS:
        with load_program(command(ENVIRONMENT, bits)) as model:
            assert model.stdout is not None
            model.stdout.readline()
            for drafts in SHOWN:
                wait_until_quiet()
                with record(INTERVAL_MS) as recording:
                    answer = ask(model, f"a{drafts} {prompt}")
                start, end = int(answer["t0_ns"]), int(answer["t1_ns"])
                edges = [*range(start, end, BIN_NS), end]
                read = [
                    recording.log.bytes_between("gpu_rd", a, b)
                    for a, b in zip(edges, edges[1:], strict=False)
                ]
                lanes.append(
                    {
                        "bits": bits,
                        "drafts": drafts,
                        "ms": (end - start) / 1e6,
                        "token_ms": [(t - start) / 1e6 for t in answer["times"]],
                        "bin_ms": BIN_NS / 1e6,
                        "gb_read": [round(one / 1e9, 4) for one in read],
                    }
                )
                print(
                    f"{bits} bits, {drafts} drafts: {len(answer['times'])} tokens in"
                    f" {lanes[-1]['ms']:.0f} ms, {sum(read) / 1e9:.1f} GB"
                )
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "race.json"
    out.write_text(json.dumps({"prompt": prompt, "lanes": lanes}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
