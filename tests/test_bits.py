from itertools import product

import pytest

from dram_per_token.bits import holm, judge_speed, signed_rank
from dram_per_token.measure import Ratio


def test_signed_rank_agrees_with_counting_every_combination_of_signs() -> None:
    logs = [0.31, -0.02, 0.11, 0.24, -0.05, 0.17, 0.4]
    ranks = {value: i for i, value in enumerate(sorted(logs, key=abs), 1)}
    found = sum(rank for value, rank in ranks.items() if value > 0)
    sums = [
        sum(rank for rank, up in enumerate(signs, 1) if up)
        for signs in product((0, 1), repeat=len(logs))
    ]
    middle = len(logs) * (len(logs) + 1) / 4
    extreme = sum(abs(one - middle) >= abs(found - middle) for one in sums)
    assert signed_rank(logs) == pytest.approx(extreme / len(sums))
    assert signed_rank([0.1 + i / 100 for i in range(8)]) == pytest.approx(2 / 256)


def test_holm_keeps_the_order_and_never_exceeds_one() -> None:
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06}
    )
    assert holm({"a": 0.9, "b": 0.8}) == {"b": 1.0, "a": 1.0}


def test_a_verdict_needs_both_the_interval_and_the_test() -> None:
    assert judge_speed(Ratio(1.2, 1.1, 1.3), 0.01) == "FASTER"
    assert judge_speed(Ratio(0.9, 0.8, 0.95), 0.01) == "SLOWER"
    assert judge_speed(Ratio(1.2, 1.1, 1.3), 0.06) == "UNDECIDED"
    assert judge_speed(Ratio(1.1, 0.99, 1.3), 0.01) == "UNDECIDED"
