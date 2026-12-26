import pytest

from dram_per_token.counters import CounterError, CounterLog

BIG = 1_506_151_156_615_680  # a real counter value: large enough to expose float rounding


def log_of(*rows: tuple[int, int]) -> CounterLog:
    return CounterLog.parse(["t_ns,call_ns,total_rd", *(f"{t},100,{v}" for t, v in rows)])


def test_interpolates_inside_a_sample_interval() -> None:
    log = log_of((0, 0), (100, 1000), (200, 1000), (300, 4000))
    assert log.bytes_between("total_rd", 50, 250) == pytest.approx(500 + 0 + 1500)


def test_adjacent_windows_add_up_with_real_counter_magnitudes() -> None:
    log = log_of((0, BIG), (1000, BIG + 777), (2000, BIG + 5000))
    parts = log.bytes_between("total_rd", 0, 700) + log.bytes_between("total_rd", 700, 2000)
    assert parts == pytest.approx(5000, abs=1)


def test_rate_averages_over_windows() -> None:
    log = log_of((0, 0), (1_000_000_000, 100), (2_000_000_000, 400))
    windows = [(0, 1_000_000_000), (1_000_000_000, 2_000_000_000)]
    assert log.rate("total_rd", windows) == pytest.approx(200)


@pytest.mark.parametrize("window", [(-1, 50), (50, 201), (100, 100)])
def test_rejects_windows_without_samples(window: tuple[int, int]) -> None:
    with pytest.raises(CounterError, match="not covered"):
        log_of((0, 0), (200, 10)).bytes_between("total_rd", *window)


def test_rejects_a_counter_that_goes_backwards() -> None:
    with pytest.raises(CounterError, match="backwards"):
        log_of((0, 10), (100, 9))


def test_rejects_empty_and_foreign_input() -> None:
    with pytest.raises(CounterError, match="header"):
        CounterLog.parse([])
    with pytest.raises(CounterError, match="samples"):
        CounterLog.parse(["t_ns,call_ns,total_rd", "0,1,2"])


def test_ignores_a_row_cut_off_by_termination() -> None:
    lines = ["t_ns,call_ns,total_rd", "0,1,0", "100,1,50", "200,1"]
    assert CounterLog.parse(lines).t_ns == [0, 100]


def test_longest_gap_only_looks_at_the_window() -> None:
    log = log_of((0, 0), (1000, 0), (1010, 0), (1020, 0), (1050, 0))
    assert log.longest_gap_ns(1005, 1015) == 10
    assert log.longest_gap_ns(1005, 1040) == 30
