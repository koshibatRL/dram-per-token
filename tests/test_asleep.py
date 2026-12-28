"""What asleep.py makes of the times of the GPU."""

import random

import pytest

from dram_per_token.asleep import (
    AFTER,
    ASLEEP,
    AWAKE,
    BEFORE,
    BUSY,
    CHAIN,
    FIRST,
    OTHER,
    WAYS,
    Chain,
    parse,
    report,
    saved_time,
)
from dram_per_token.awake import BLOCKS, Row


def chains(faster: dict[str, float], seed: int = 0, n: int = 400) -> list[Chain]:
    """Chains that take longer and longer, and are so much faster in some ways."""
    rng = random.Random(seed)
    times = (6000 * rng.gauss(1, 0.003) for _ in range(n))
    return [
        Chain(way, ASLEEP, 5, 4 + i % 6, [round((t + i) * (1 - faster[way]))] * CHAIN)
        for i, (way, t) in enumerate(zip(rng.choices(WAYS, k=n), times, strict=True))
    ]


def rows(after: float, before: float, other: float, busy: float = 0) -> list[Row]:
    """The numbers are shares of what an awake core brings."""
    faster = {ASLEEP: 0.0, AWAKE: 0.04, AFTER: 0.04 * after}
    faster |= {BEFORE: 0.04 * before, OTHER: 0.04 * other, BUSY: 0.04 * busy}
    return [{"block": b, "valid": True, "chains": chains(faster, b)} for b in range(BLOCKS)]


def test_the_time_of_a_token_ends_with_its_last_command_buffer() -> None:
    ends = " ".join(f"{1 + 0.001 * (k + 1):.7f}" for k in range(2 * CHAIN))
    whole, awake = [f"1.0 {ends}", "asleep 4 4"], [f"1.0 {ends}", "awake 4 7"]
    prompt, broken = ["0.5 0.6"], ["1.0 1.1 1.2", "awake 4 5"]
    found = parse([*prompt, *broken, *whole * FIRST, *awake])
    assert found == [Chain(AWAKE, ASLEEP, 4, 7, [2000] * CHAIN)]


def test_later_chains_may_take_longer() -> None:
    faster = dict(zip(WAYS, (0, 0.04, 0.03, 0.01, 0, 0), strict=True))
    assert saved_time(chains(faster, n=600)) == pytest.approx(faster, abs=0.002)


@pytest.mark.parametrize(
    ("shares", "word"),
    [
        ((0.9, 0.2, 0.0), "IN THE CACHES"),
        ((0.1, 0.0, 0.0), "NOT IN THE CACHES"),
        ((0.9, 0.9, 0.0), "UNDECIDED"),
        ((0.9, 0.2, 0.0, 0.9), "NOT IN THE CACHES"),
        ((0.9, 0.2, 0.9), "NOT IN THE CACHES"),
        ((0.5, 0.2, 0.0), "UNDECIDED"),
    ],
)
def test_the_verdict(
    shares: tuple[float, ...], word: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert report(rows(*shares))
    assert capsys.readouterr().out.splitlines()[-1] == word


def test_a_missing_start_leaves_no_result() -> None:
    assert not report(rows(0.9, 0.2, 0.0)[1:])
