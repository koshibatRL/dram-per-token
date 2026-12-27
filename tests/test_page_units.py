import pytest

from dram_per_token.page_units import EVERY, SEEN, UNITS, fitting, predicted


def test_the_loads_can_tell_the_units_apart() -> None:
    for unit in UNITS:
        assert fitting({every: predicted(every, unit) for every in (1, *EVERY)}) == [unit]
    assert fitting(dict.fromkeys((1, *EVERY), 100.0)) == []


def test_other_units_do_not_look_like_128_kb() -> None:
    assert fitting({1: 42.5, 2: 42.5, 4: 42.5, 8: 45.5, 32: 79.6}) == []  # 1,024 of 64 KB
    assert fitting({1: 45.5, 2: 46.5, 4: 48.0, 8: 50.0, 32: 79.6}) == []  # a gradual rise


def test_what_was_seen_before_led_to_128_kb() -> None:
    all_pages, few_pages = (predicted(every, 8) for every in SEEN)
    assert all_pages == pytest.approx(45.5, rel=0.01)
    assert few_pages == pytest.approx(53.5, rel=0.01)
