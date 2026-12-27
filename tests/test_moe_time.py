import pytest

from dram_per_token.moe_time import BUFFER, CALL, Call, calls_of, divide

MS = 1_000_000
MODEL, DRAFT = 11, 22  # addresses of the two contexts


def test_every_moment_belongs_to_one_part() -> None:
    """Two checks in 100 ms: gaps count as preparing only while the server computes something."""
    calls = [
        Call(False, 25, -30, -20, [(-19, 0.5)]),  # the prompt; its end reaches into the answer
        Call(True, 3, -0.2, 4, [(3, 10), (9, 12)]),  # the buffers overlap
        Call(False, 4, 12, 20, [(15, 40)]),
        Call(True, -4, 41, 43, [(42, 45)]),
        Call(False, 4, 50, 55, [(52, 99)]),
        Call(True, -4, 99, 101, [(100.5, 104)]),  # after the last token
    ]
    parts = divide(calls, 100)
    assert parts.checks == 2
    assert parts.draft == pytest.approx((9 + 3) / 2)
    assert parts.model == pytest.approx((0.5 + 25 + 47) / 2)
    # 0.5-3, 12-15, 41-42, 50-52 and 99-100
    assert parts.preparing == pytest.approx((2.5 + 3 + 1 + 2 + 1) / 2)
    # 40-41 and 45-50
    assert parts.waiting == pytest.approx((1 + 5) / 2)
    assert parts.total == pytest.approx(100 / 2)


def test_the_first_check_may_start_before_the_first_token() -> None:
    calls = [
        Call(False, 25, -30, -20, [(-19, -1)]),
        Call(False, 1, -0.3, 2, [(-0.1, 9)]),
        Call(False, 1, 10, 12, [(11, 19)]),
        Call(False, 1, 19.8, 21, [(19.9, 29)]),  # prepared, but its token is not in the answer
    ]
    assert divide(calls, 20).checks == 2


def test_calls_are_told_apart_by_the_rows_they_take_in() -> None:
    spans = [
        (BUFFER, 1, 0, 0, 2 * MS, 3 * MS),
        (CALL, 1, MODEL, 4, 1 * MS, 2 * MS),
        (CALL, 2, DRAFT, -4, 4 * MS, 5 * MS),
        (BUFFER, 2, 0, 4 * MS, 5 * MS, 6 * MS),
        (CALL, 3, DRAFT, 3, 7 * MS, 8 * MS),
    ]
    found = calls_of(spans, 1 * MS)
    assert [(call.drafting, call.entries) for call in found] == [(False, 4), (True, -4), (True, 3)]
    assert found[0].gpu == [(1.0, 2.0)]
    with pytest.raises(RuntimeError, match="not a computation"):
        calls_of([(BUFFER, 0, 0, 0, 1, 2)], 0)
