import dataclasses

from dram_per_token.dram_share import CACHE, Arms
from dram_per_token.measure import Run
from dram_per_token.rows import ROWS, judge_block, name_of

RUN = Run(1.0, 1.0, 1.0, 1, 1.0, 1e9, (1e9, 1e9, 1e9), {})


def passes(ms: dict[int, float]) -> dict[str, Arms]:
    return {
        name_of(rows): {
            CACHE: [
                dataclasses.replace(RUN, details={"gpu_ms": ms[rows] * (1 + i / 1e4)})
                for i in range(9)
            ]
        }
        for rows in ROWS
    }


def test_blocks_show_as_steps() -> None:
    in_blocks = {rows: 17.0 * -(-rows // 8) for rows in ROWS}
    assert judge_block(passes(in_blocks)) == "BLOCKS OF EIGHT"
    assert judge_block(passes({rows: 3.0 * rows for rows in ROWS})) == "NO BLOCKS"
    limited_by_dram = dict.fromkeys(ROWS, 17.0)
    assert judge_block(passes(limited_by_dram)) == "NO BLOCKS"
