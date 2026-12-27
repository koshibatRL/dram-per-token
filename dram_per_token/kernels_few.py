"""Do kernels for 2 to 4 tokens make checks of drafts faster?

Compares a build of llama.cpp of 2026-12-27, the same plus the kernels of kernels_shared.py, and
that plus src/llama_few_b13728.patch, in the same way as kernels.py. The first of them has to be as
fast as in the quiet run of kernels_new.py; otherwise the answers do not count. The criteria were
fixed before the final run; see docs/specs.
"""

import json
import sys
from dataclasses import replace

from dram_per_token.counters import ROOT
from dram_per_token.kernels import REPLACED, Build, Rows, compare
from dram_per_token.kernels_new import FOLDER, PROGRAMS
from dram_per_token.kernels_shared import BUILDS as OLDER
from dram_per_token.moe import DRAFTS, PROMPTS, name_of
from dram_per_token.moe_time import middle

FEW = Build(
    FOLDER / "llama.cpp-b13728-few" / "build" / "bin",
    PROGRAMS,
    replaced=(*REPLACED, "few"),
    reads_like=("shared",),
)
BUILDS = {
    "b13728": OLDER["b13728"],
    "shared": replace(OLDER["shared"], reads_like=()),  # known to read more; not the question here
    "few": FEW,
}
OUT = ROOT / "results" / "kernels_few.json"
QUIET = ROOT / "results" / "kernels_new.json"
STEADY = 0.02  # two quiet runs differed by up to 0.9%, a disturbed one by up to 2.9%


def ms_per_token(rows: Rows, version: str, drafts: int) -> float:
    names = [f"{version} {name_of(drafts, prompt)}" for prompt in range(PROMPTS)]
    answers = [next(x for x in rows[name] if x["valid"]) for name in names]
    return middle([x["ms"] / x["tokens"] for x in answers])


def steady(new: Rows, old: Rows, version: str, drafts: tuple[int, ...]) -> bool:
    """Whether a version that did not change is as fast as before."""
    found = [ms_per_token(new, version, k) / ms_per_token(old, version, k) - 1 for k in drafts]
    print(f"{version}, {drafts} drafts, time against the earlier run:", end=" ")
    print(", ".join(f"{change:+.1%}" for change in found))
    return all(abs(change) <= STEADY for change in found)


def main() -> int:
    code = compare(BUILDS, OUT, ["check", "answers", "steps"])
    saved, quiet = json.loads(OUT.read_text()), json.loads(QUIET.read_text())
    for setup, found in saved.items():
        if "answers" in found:
            print(f"\n== {setup}: was the computer as quiet as before?")
            new, old = found["answers"]["runs"], quiet[setup]["answers"]["runs"]
            if not steady(new, old, "b13728", DRAFTS[:3]):
                print("INVALID: the speeds of the answers do not count")
                code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
