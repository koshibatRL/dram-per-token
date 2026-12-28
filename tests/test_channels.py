import random
from collections import Counter
from itertools import combinations
from typing import Any

import pytest

from dram_per_token.channels import (
    IN_KB,
    KBS,
    by_distance,
    calm,
    channel,
    report,
    slowest,
    spread,
    strides,
    verdicts,
    where,
)
from dram_per_token.row_mates import BLOCKS, GROUPS, PAGES, Place

OFFSETS = [0, 10, 2, 1]


def of(bank: int) -> int:
    """The channel of a bank."""
    group, number = divmod(bank // IN_KB, KBS)
    return number ^ OFFSETS[group]


def test_channels_hold_every_bank_once() -> None:
    banks = [bank for c in range(KBS) for bank in channel(c, OFFSETS)]
    assert sorted(banks) == list(range(GROUPS * BLOCKS))
    assert all({of(bank) for bank in channel(c, OFFSETS)} == {c} for c in range(KBS))


def test_the_comparison_differs_only_in_the_channels() -> None:
    one, four = channel(5, OFFSETS), spread([5, 7, 1, 12], OFFSETS)
    assert Counter(of(bank) for bank in four) == {5: 4, 7: 4, 1: 4, 12: 4}
    for banks in (one, four):
        assert Counter(bank // BLOCKS for bank in banks) == dict.fromkeys(range(GROUPS), IN_KB)


def test_strides_on_a_known_place() -> None:
    place: Place = {page: (page % GROUPS, page % BLOCKS) for page in range(PAGES)}
    assert where(place, 5, OFFSETS) == 1 ^ 10
    found = strides(place, OFFSETS)
    assert sum(found["pages_by_channel"]) == PAGES
    assert sum(found["channels_of_16_pages"]) == PAGES // KBS


def test_disturbed_rounds_do_not_count() -> None:
    one, several, none = frozenset({5}), frozenset({5, 9}), frozenset[int]()
    assert calm([(0, 1, one)] * 25 + [(0, 1, none)] * 74 + [(0, 1, several)])
    assert not calm([(0, 1, one)] * 25 + [(0, 1, none)] * 73 + [(0, 1, several)] * 2)


def example(limit: float = 12.7) -> dict[str, Any]:
    kbs = [(g, c) for g in range(GROUPS) for c in range(KBS)]
    rng = random.Random(1)
    every_two = [
        [*a, *b, (8.6 if a[1] ^ OFFSETS[a[0]] == b[1] ^ OFFSETS[b[0]] else 9.7) + rng.random() / 5]
        for a, b in combinations(kbs, 2)
    ]
    rates = {
        "8 of a channel": [8.6] * 15,
        "16 of a channel": [limit] * 15,
        "16 of four channels": [21.4] * 15,
        "32 of two channels": [25.2] * 120,
    }
    return {
        "seed": 1,
        "quiet": [True, True, True],
        "held_out": {"same bank": (1000, 1000), "other group": (0, 1000)},
        "misplaced": 0,
        "placed": 16200,
        "repeated": 1,
        "offsets": OFFSETS,
        "rates": rates,
        "all_banks": 187.0,
        "every_two": every_two,
        "pages_by_channel": [1012] * 16,
        "channels_of_16_pages": [0] * 17,
    }


def test_verdicts_on_known_rates(capsys: pytest.CaptureFixture[str]) -> None:
    found = example()
    assert slowest(found) == (90, 90)
    assert report(found)
    assert "10 of group 1, 2 of group 2, 1 of group 3" in capsys.readouterr().out
    assert list(verdicts(example(limit=17.0)).values()) == [True, False, False, False, True]
    disturbed: list[dict[str, Any]] = [
        {"misplaced": 100},
        {"placed": 338},
        {"quiet": [True, False, True]},
        {"held_out": {"other group": (0, 1000)}},
    ]
    for change in disturbed:
        assert set(verdicts(found | change).values()) == {False, None}
    assert not report({"seed": 1, "stopped": "other programs kept the memory busy"})


def test_a_wrong_rule_is_refused() -> None:
    found = example()
    assert by_distance(found)[0] < 9 < min(rate for xor, rate in by_distance(found).items() if xor)
    for wrong in ([0, 10, 2, 0], [0, 10, 2, 9], [0, 2, 10, 1], [0, 0, 0, 0]):
        told, expected = slowest(found | {"offsets": wrong})
        assert told <= expected / 2
    shared = found["rates"] | {"32 of two channels": [25.2] * 119 + [12.7]}
    name = "another 16 banks have a limit of their own"
    assert verdicts(found)[name] and not verdicts(found | {"rates": shared})[name]
