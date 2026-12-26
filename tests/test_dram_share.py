import dataclasses
import time

import pytest

from dram_per_token.counters import ROOT, record
from dram_per_token.dram_share import (
    CACHE,
    DRAM,
    MIN_TAKEN_BYTES_PER_S,
    RIVAL_BYTES,
    share,
    usable,
    verdict,
)
from dram_per_token.measure import Run, ask, load_program

RUN = Run(1.0, 1.0, 1.0, 1, 1.0, 1e9, (1e9, 1e9, 1e9), {"gpu_ms": 1.0})


def arms(cache_ms: float, dram_ms: float) -> dict[str, list[Run]]:
    return {
        arm: [dataclasses.replace(RUN, details={"gpu_ms": ms * (1 + i / 1e4)}) for i in range(9)]
        for arm, ms in ((CACHE, cache_ms), (DRAM, dram_ms))
    }


def test_the_share_lies_between_arithmetic_and_the_read_loop() -> None:
    loop = arms(10, 14)
    assert share(arms(20, 28), loop).value == pytest.approx(1)
    assert share(arms(20, 20), loop).value == pytest.approx(0)
    assert share(arms(20, 22), loop).value == pytest.approx(0.25)
    assert verdict(share(arms(20, 26), loop)) == "MOSTLY DRAM"
    assert verdict(share(arms(20, 22), loop)) == "MOSTLY NOT DRAM"


def test_each_arm_needs_its_own_traffic() -> None:
    busy = dataclasses.replace(RUN, other_bytes_per_s=MIN_TAKEN_BYTES_PER_S)
    assert usable(RUN, CACHE) and not usable(RUN, DRAM)
    assert usable(busy, DRAM) and not usable(busy, CACHE)


def test_the_rival_takes_bandwidth_only_when_it_should() -> None:
    with load_program([str(ROOT / "build" / "rival")]) as rival, record(2) as recording:
        spans = {}
        for arm, size in (*RIVAL_BYTES.items(), ("asleep", 0)):
            ask(rival, str(size))
            time.sleep(0.1)
            start = time.monotonic_ns()
            time.sleep(0.2)
            spans[arm] = (start, time.monotonic_ns())
        time.sleep(0.01)
    rates = {arm: recording.log.rate("pcpu_rd", [span]) for arm, span in spans.items()}
    assert rates[DRAM] > MIN_TAKEN_BYTES_PER_S > 5 * rates[CACHE]
    assert rates["asleep"] < rates[DRAM] / 5
