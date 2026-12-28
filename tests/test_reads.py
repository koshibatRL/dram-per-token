"""What reads.py makes of the times of the server."""

import pytest

from dram_per_token.awake import BLOCKS, Row
from dram_per_token.reads import LENGTHS, PATCHED, ms, report
from dram_per_token.server import PLAIN


def rows(patched: float) -> list[Row]:
    """Runs in which our server takes `patched` times as long, give or take a little."""
    return [
        {
            "version": name,
            "block": block,
            "valid": True,
            "reads": [
                {"tokens": n, "ms": n * times * (1 + block % 2 / 1000)} for n in (*LENGTHS, 128)
            ],
        }
        for block in range(BLOCKS)
        for name, times in ((PLAIN, 1.0), (PATCHED, patched * (1 + block % 3 / 1000)))
    ]


def test_the_time_is_per_token() -> None:
    reads = [{"tokens": 128, "ms": 100}, {"tokens": 128, "ms": 156}, {"tokens": 512, "ms": 1}]
    assert ms(128, {"reads": reads}) == pytest.approx(1)


@pytest.mark.parametrize(
    ("patched", "word"), [(0.8, "FASTER"), (1.0, "CHANGES LITTLE"), (1.25, "SLOWER")]
)
def test_the_verdict(patched: float, word: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert report(rows(patched))
    assert capsys.readouterr().out.count(word) == len(LENGTHS)


def test_a_missing_run_leaves_no_result() -> None:
    assert not report(rows(1.0)[1:])
