"""How many tokens can one pass check before arithmetic takes over from DRAM?

MLX 0.32.5 computes 3 to 8 rows as one block of eight, and 9 to 16 as two. If DRAM sets the time
of a pass until the arithmetic needs longer, the time follows from two numbers per model. The
criteria were fixed before the first run; see docs/specs.
"""

import sys
from collections.abc import Mapping
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.dram_share import CACHE, Arms, experiment, gpu_ms
from dram_per_token.measure import Ratio, judge, ratio

ROWS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16)
FULL = 8  # rows in one block
SAME, STEP = 1.10, 1.50


def name_of(rows: int) -> str:
    return f"verify {rows}"


def against(runs: Mapping[str, Arms], rows: int, base: int) -> Ratio:
    """GPU time of a pass, relative to that of a pass over another number of rows."""
    new, old = ([gpu_ms(r) for r in runs[name_of(n)][CACHE]] for n in (rows, base))
    return ratio(new, old)


def judge_block(runs: Mapping[str, Arms]) -> str:
    """Three rows must cost as much as eight, and nine clearly more."""
    few = [judge(against(runs, FULL, rows), SAME) for rows in ROWS if 3 <= rows < FULL]
    step = judge(against(runs, FULL + 1, FULL), STEP)
    if step == "above" and all(one == "below" for one in few):
        return "BLOCKS OF EIGHT"
    return "NO BLOCKS" if step == "below" or "above" in few else "UNDECIDED"


def report_rows(_: str, runs: Mapping[str, Arms]) -> None:
    print("rows  GPU time against 1 row        against 8 rows")
    for rows in ROWS:
        print(f"{rows:4d}  {against(runs, rows, 1)}  {against(runs, rows, FULL)}")
    print(judge_block(runs))


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "rows.json"
    passes = [name_of(rows) for rows in ROWS]
    return experiment(dict.fromkeys(("dense, 8 bits", "dense, 4 bits"), passes), out, report_rows)


if __name__ == "__main__":
    sys.exit(main())
