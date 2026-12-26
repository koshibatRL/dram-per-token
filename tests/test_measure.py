import random

from dram_per_token.dram_share import COMPUTE, LOOP, OTHER_LOOP
from dram_per_token.measure import EDGE_NS, Ratio, edge_ns, judge, ratio


def test_our_own_loads_have_no_idle_edge() -> None:
    """They warm up until the run starts, so looking earlier would count the warm-up too."""
    assert [edge_ns(name, {}) for name in (LOOP, OTHER_LOOP, COMPUTE)] == [0, 0, 0]
    assert [edge_ns(name, {}) for name in ("verify 5", "plain 1", "a0/8 3")] == [EDGE_NS] * 3
    assert edge_ns("a0 3", {"warm": True}) == 0


def test_ratio_recovers_a_known_difference() -> None:
    rng = random.Random(1)
    slow = [rng.gauss(160, 2) for _ in range(8)]
    fast = [rng.gauss(200, 2) for _ in range(8)]
    found = ratio(slow, fast)
    assert found.low < 0.8 < found.high
    assert judge(found, 0.95) == "below"
    assert judge(Ratio(0.95, 0.94, 0.96), 0.95) == "undecided"
