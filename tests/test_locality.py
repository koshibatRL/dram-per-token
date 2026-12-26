import subprocess

import pytest

from dram_per_token.locality import above, fit
from dram_per_token.scatter import LOAD
from dram_per_token.units import UNITS, enough, extra, halves, name_of


def test_shuffled_reads_cover_every_byte_once() -> None:
    subprocess.run([*LOAD, "--check"], check=True, capture_output=True)


def test_watts_above_a_reference_load() -> None:
    line = fit([{"gb_per_s": gb, "dram_w": 0.5 + 0.03 * gb} for gb in (50, 100, 190)])
    assert line == pytest.approx((0.5, 0.03))
    assert above({"gb_per_s": 80, "dram_w": 3.3}, line) == pytest.approx(0.4)


def test_the_price_of_opening_a_row_is_shared_by_the_bytes_read_from_it() -> None:
    power = {name_of(u): [{"gb_per_s": 100.0, "dram_w": 3.0 + 100 / u}] for u in UNITS}
    assert halves(extra(power))
    assert enough(power) == 512
    flat = {name_of(u): [{"gb_per_s": 100.0, "dram_w": 4.0 if u < 4096 else 3.0}] for u in UNITS}
    assert not halves(extra(flat))
    assert enough(flat) == 4096
