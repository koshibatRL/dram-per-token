"""Which blocks of 256 bytes in a page of 16 KB lie in the same row of DRAM?

Two reads that need the same row are not a conflict, but they share the bank and its wires, so the
second one may come later. The criteria were fixed before the first run; see docs/specs.
"""

import json
import sys
from collections.abc import Sequence

from dram_per_token.banks import Found, measure
from dram_per_token.counters import ROOT
from dram_per_token.environment import describe

SEEDS = (7, 8, 9)
VISIBLE_NS = 2.0  # later than the usual pair of the page, in every run


def mates(runs: Sequence[Found]) -> list[int]:
    """The XOR of block numbers for which the second read comes later."""
    extra = [run["extra_ns_by_xor_of_blocks"] for run in runs]
    return [i for i in range(1, len(extra[0])) if min(one[i] for one in extra) > VISIBLE_NS]


def verdict(found: Sequence[int]) -> str:
    if not found:
        return "NO SIGN OF A SHARED ROW"
    group = {0, *found}
    if any(a ^ b not in group for a in group for b in group):
        return "NOT A GROUP: the delay is not explained by shared rows"
    return f"{len(group)} BLOCKS OF A PAGE SHARE SOMETHING"


def report(runs: Sequence[Found]) -> None:
    for run in runs:
        extra = run["extra_ns_by_xor_of_blocks"]
        later = sorted(range(1, len(extra)), key=lambda i: -extra[i])[:8]
        print(
            f"halves of a block {extra[0]:+.1f} ns; other blocks from {min(extra[1:]):+.2f} ns to",
            ", ".join(f"{extra[i]:+.2f} (XOR {i})" for i in later),
        )
    print(f"{mates(runs)}: {verdict(mates(runs))}")


def main() -> int:
    environment = describe()
    runs = measure(SEEDS)
    out = ROOT / "results" / "page.json"
    out.write_text(json.dumps({"environment": environment, "runs": runs}, indent=1) + "\n")
    print(f"{environment['power']}, display {environment['display']}")
    report(runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
