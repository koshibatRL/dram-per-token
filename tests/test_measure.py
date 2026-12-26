from dram_per_token.dram_share import COMPUTE, LOOP, OTHER_LOOP
from dram_per_token.measure import EDGE_NS, edge_ns


def test_our_own_loads_have_no_idle_edge() -> None:
    """They warm up until the run starts, so looking earlier would count the warm-up too."""
    assert [edge_ns(name, {}) for name in (LOOP, OTHER_LOOP, COMPUTE)] == [0, 0, 0]
    assert [edge_ns(name, {}) for name in ("verify 5", "plain 1", "a0/8 3")] == [EDGE_NS] * 3
    assert edge_ns("a0 3", {"warm": True}) == 0
