import subprocess

import pytest

from dram_per_token.counters import ROOT
from dram_per_token.measure import Ratio, Run, ask, counted_over_expected, load_program, within
from dram_per_token.skip_check import LOAD, MAX_ERROR

READY = (ROOT / "build" / "mlx-env" / "ready").exists() and (ROOT / "build" / "teal").exists()
needs_kernel = pytest.mark.skipif(not READY, reason="run `make skip-check` once to fetch it")


def run_reading(counted: float) -> Run:
    return Run(1000, counted, 0.1, 10, 9.0, 0.0, (0.0,))


def test_a_busy_or_unsteady_display_drops_the_run() -> None:
    steady, busy, unsteady = (
        Run(1000, 1000, 0.1, 10, 9.0, 0.0, idle)
        for idle in ((1.5e9, 1.4e9, 1.6e9), (4e9, 4e9, 4e9), (0.1e9, 0.2e9, 1.5e9))
    )
    assert steady.valid
    assert not busy.valid
    assert not unsteady.valid


def test_the_whole_interval_must_be_inside() -> None:
    assert within(Ratio(1.04, 1.03, 1.05))
    assert not within(Ratio(1.04, 1.03, 1.06))
    assert not within(Ratio(0.96, 0.94, 0.97))


def test_extra_reads_show_up_in_the_ratio() -> None:
    found = counted_over_expected([run_reading(counted) for counted in (1190, 1200, 1210)])
    assert found.value == pytest.approx(1.2)
    assert not within(found)


@needs_kernel
def test_kernel_result_and_calculated_bytes() -> None:
    with load_program(LOAD) as process:
        assert process.stdout is not None
        process.stdout.readline()
        assert ask(process, "check 0")["worst_error"] < MAX_ERROR
        per_sweep = {}
        for name in ("true 0", "true 50", "t128 50", "bare 0", "fake 0", "fake 50"):
            answer = ask(process, name)
            per_sweep[name] = answer["bytes"] / answer["sweeps"]
    # 32 matrices of 2560 rows; a row is 4608 bytes of weights and 576 of scales.
    vector = 2560 * 2
    assert per_sweep["true 0"] == 32 * (2560 * 5184 + vector)
    assert per_sweep["bare 0"] == 32 * (2560 * 4608 + vector)
    assert per_sweep["fake 0"] == per_sweep["fake 50"] == per_sweep["true 0"]
    assert per_sweep["t128 50"] == per_sweep["true 50"]
    assert per_sweep["true 50"] / per_sweep["true 0"] == pytest.approx(0.5, abs=0.01)


@needs_kernel
def test_the_kernel_cannot_reach_the_network_or_our_files() -> None:
    python = LOAD[: LOAD.index(str(ROOT / "src" / "skip_load.py"))]
    for attempt in (
        "import socket; socket.create_connection(('127.0.0.1', 9), 1)",
        f"open({str(ROOT / 'build' / 'escaped')!r}, 'w')",
    ):
        done = subprocess.run([*python, "-c", attempt], capture_output=True, text=True)
        assert "Operation not permitted" in done.stderr
