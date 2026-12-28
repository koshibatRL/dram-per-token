import pytest

from dram_per_token.locality import STREAM
from dram_per_token.neighbours import NAMES, extra, in_order, shuffled, unsteady, verdicts, woven

WATTS = (-0.1, 0.0, 0.5, 2.1, 2.2, 2.1, 0.6, 2.1, 0.1, 0.1, 0.4, 2.2)


def test_the_verdicts_need_every_round() -> None:
    watts = dict(zip(NAMES, WATTS, strict=True))
    power = {name: {"gb_per_s": 190.0, "dram_w": 6.0 + more} for name, more in watts.items()}
    power |= {
        name: {"gb_per_s": gb, "dram_w": gb / 38 + 1.0}
        for name, gb in zip(STREAM, (190.0, 57.0), strict=True)
    }
    found = extra(power)
    assert found == pytest.approx(watts)
    assert all(verdicts([found, found]).values())
    for name, other in (
        (in_order(32), 0.4),
        (shuffled(128), 1.5),
        (in_order(256), 1.35),
        (shuffled(32, 256), 0.5),
        (woven(512), 1.5),
        (woven(128), 0.4),
        (shuffled(32, 256), -0.5),
    ):
        held = list(verdicts([found, found | {name: other}]).values())
        assert held.count(False) == 1, name


def test_a_round_with_other_traffic_is_found() -> None:
    steady = {name: {"gb_per_s": 190.0} for name in (*STREAM, *NAMES)}
    slower = steady | {woven(512): {"gb_per_s": 170.0}}
    assert unsteady([steady] * 5) == []
    assert unsteady([steady] * 4 + [slower]) == [woven(512)]
