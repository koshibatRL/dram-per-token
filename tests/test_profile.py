import dataclasses

import pytest

from dram_per_token.dram_share import CACHE, DRAM
from dram_per_token.measure import Run
from dram_per_token.profile import check_loop, summarize

RUN = Run(0.0, 40e9, 0.2, 10, 20.0, 1e9, (1e9, 1e9, 1e9), {"gpu_ms": 16.0})


def test_a_profile_is_per_step_and_uses_the_runs_with_free_bandwidth() -> None:
    slower = dataclasses.replace(RUN, sweep_ms=24.0, details={"gpu_ms": 20.0})
    loop = {
        arm: [dataclasses.replace(RUN, details={"gpu_ms": ms})] * 6
        for arm, ms in ((CACHE, 10.0), (DRAM, 15.0))
    }
    found = summarize({CACHE: [RUN] * 6, DRAM: [slower] * 6}, loop)
    assert found.gigabytes == pytest.approx(4)
    assert (found.step_ms, found.gpu_ms) == (20.0, 16.0)
    assert found.gb_per_s == pytest.approx(250)
    assert found.dram_share.value == pytest.approx(0.5)


def test_a_load_of_known_size_has_to_be_counted_right_and_to_suffer() -> None:
    def loop(counted: float, slowed_ms: float) -> dict[str, list[Run]]:
        run = dataclasses.replace(RUN, expected_bytes=40e9, counted_bytes=counted)
        return {
            arm: [dataclasses.replace(run, details={"gpu_ms": ms})] * 6
            for arm, ms in ((CACHE, 10.0), (DRAM, slowed_ms))
        }

    check_loop(loop(40e9, 15.0))
    with pytest.raises(SystemExit, match="counted bytes"):
        check_loop(loop(37e9, 15.0))
    with pytest.raises(SystemExit, match="too little effect"):
        check_loop(loop(40e9, 10.0))
