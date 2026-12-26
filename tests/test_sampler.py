import subprocess
import time

import pytest

from dram_per_token.counters import SAMPLER, record


def test_shares_a_clock_with_python_and_keeps_its_interval() -> None:
    start = time.monotonic_ns()
    with record(interval_ms=5) as recording:
        time.sleep(0.5)
    end = time.monotonic_ns()
    log = recording.log
    assert start < log.t_ns[0] < log.t_ns[-1] < end
    steps = sorted(b - a for a, b in zip(log.t_ns, log.t_ns[1:], strict=False))
    assert steps[len(steps) // 2] == pytest.approx(5_000_000, rel=0.1)


def test_total_covers_the_requesters_it_is_split_into() -> None:
    with record(interval_ms=20) as recording:
        time.sleep(0.5)
    log = recording.log
    window = log.t_ns[0], log.t_ns[-1]
    parts = sum(
        log.bytes_between(f"{who}_rd", *window) for who in ("gpu", "pcpu", "ecpu", "display")
    )
    assert 0 < parts <= log.bytes_between("total_rd", *window) * 1.05


@pytest.mark.parametrize("interval_ms", [2, 50])
def test_covers_the_whole_block(interval_ms: float) -> None:
    for _ in range(5):
        with record(interval_ms) as recording:
            start = time.monotonic_ns()
            time.sleep(0.003)
            end = time.monotonic_ns()
        assert recording.log.bytes_between("total_rd", start, end) >= 0


@pytest.mark.parametrize(
    "arguments", [["--interval-ms", "0"], ["--interval-ms", "abc"], ["--interval-ms"], ["--what"]]
)
def test_rejects_bad_arguments(arguments: list[str]) -> None:
    result = subprocess.run([str(SAMPLER), *arguments], capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert result.stdout == ""
