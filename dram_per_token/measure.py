"""Shared parts of the checks: quiet time, load programs, counted bytes and verdicts."""

import json
import math
import random
import statistics
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from dram_per_token.counters import ROOT, CounterLog, record

INTERVAL_MS = 2
RUN_MS = 80
REPORTED = {"t0_ns", "t1_ns", "bytes", "sweeps", "sweep_ms"}  # by every load, for every run
LOAD = [str(ROOT / "build" / "mv_load"), str(ROOT / "src" / "mv_load.metal")]
CONTROL = "sweep 8192 2048 dot pairs each"  # our own load, already checked against the counters
IDLE = ("idle 1", "idle 2", "idle 3")  # what the display and other programs read meanwhile
EDGE_NS = 5_000_000  # idle time counted on each side, so no sample straddles the load
TOLERANCE = 0.05
ROOM_BELOW = 0.90  # share of the bandwidth that our own load reaches

# Reads by anything but the GPU. Busy programs slow generation down, so wait for them to finish
# and repeat the runs they disturbed anyway.
MAX_OTHER_BYTES_PER_S = 5e9
START_BELOW_BYTES_PER_S = 3e9  # leaves room for what the load's own CPU work reads
QUIET_TIMEOUT_S = 240

# The display alone keeps the GPU reading, so its share is subtracted. A round counts only when
# that share is small and steady: a spread of 1 GB/s is about 1% of what the kernels read.
MAX_IDLE_BYTES_PER_S = 3e9
MAX_IDLE_SPREAD_BYTES_PER_S = 1e9

# Someone else's code: no network, and no writes outside the temporary folder.
SANDBOX = (
    "(version 1)(allow default)(deny network*)"
    '(deny file-write*)(allow file-write* (subpath "/private/var/folders") (subpath "/dev"))'
)


@dataclass(frozen=True)
class Ratio:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} (95% {self.low:.3f}-{self.high:.3f})"


def ratio(top: Sequence[float], bottom: Sequence[float], draws: int = 4000) -> Ratio:
    """Ratio of medians with a 95% bootstrap interval."""
    rng = random.Random(0)
    estimates = sorted(
        statistics.median(rng.choices(top, k=len(top)))
        / statistics.median(rng.choices(bottom, k=len(bottom)))
        for _ in range(draws)
    )
    value = statistics.median(top) / statistics.median(bottom)
    return Ratio(value, estimates[int(draws * 0.025)], estimates[int(draws * 0.975)])


def judge(effect: Ratio, limit: float) -> str:
    """Compare a ratio with a limit; stay undecided when the interval contains the limit."""
    if effect.low > limit:
        return "above"
    return "below" if effect.high < limit else "undecided"


@dataclass(frozen=True)
class Run:
    expected_bytes: float
    counted_bytes: float
    seconds: float
    sweeps: float
    sweep_ms: float
    other_bytes_per_s: float
    idle_bytes_per_s: tuple[float, ...]
    details: dict[str, Any] = field(default_factory=dict)  # whatever else the load reported

    @property
    def gb_per_s(self) -> float:
        """Counted bytes over the settled time of a sweep; the control has no sweeps."""
        return self.counted_bytes / self.sweeps / (self.sweep_ms or self.seconds * 1e3) / 1e6

    @property
    def steady(self) -> bool:
        """What the display reads is small and even, and the run was not interrupted."""
        idle = self.idle_bytes_per_s
        return (
            max(idle) <= MAX_IDLE_BYTES_PER_S
            and max(idle) - min(idle) <= MAX_IDLE_SPREAD_BYTES_PER_S
            and math.isfinite(self.sweep_ms)
        )

    @property
    def valid(self) -> bool:
        return self.steady and self.other_bytes_per_s <= MAX_OTHER_BYTES_PER_S


def within(found: Ratio, tolerance: float = TOLERANCE) -> bool:
    """The whole interval must lie inside the tolerance."""
    return 1 - tolerance <= found.low and found.high <= 1 + tolerance


def counted_over_expected(runs: Sequence[Run]) -> Ratio:
    return ratio([run.counted_bytes / run.expected_bytes for run in runs], [1.0])


def edge_ns(name: str, answer: Mapping[str, Any]) -> int:
    """How far to look beyond a run for bytes that the sampler reports late.

    Our own loads, and those that say so, read right up to the start of the run. They have no
    idle edge to include.
    """
    warm = answer.get("warm", name.startswith(CONTROL.split()[0]))
    return 0 if warm else EDGE_NS


def measure_round(
    programs: Mapping[str, "subprocess.Popen[str]"],
    names: Sequence[str],
    rng: random.Random,
    run_ms: int = RUN_MS,
    prepare: Callable[[], object] = lambda: None,
) -> dict[str, Run]:
    """Run every setting once, in random order, and subtract what is read while idle.

    `prepare` runs once the machine is quiet, so it may start something that is not.
    """
    wait_until_quiet()
    prepare()
    answers = {}
    order = [*names, *IDLE]
    rng.shuffle(order)
    with record(INTERVAL_MS) as recording:
        for name in order:
            time.sleep(2 * EDGE_NS / 1e9)
            answers[name] = ask(programs[name], name, RUN_MS if name in IDLE else run_ms)
        time.sleep(2 * EDGE_NS / 1e9)
    spans = {name: (int(a["t0_ns"]), int(a["t1_ns"])) for name, a in answers.items()}
    idle = tuple(recording.log.rate("gpu_rd", [spans[name]]) for name in IDLE)
    runs = {}
    for name in names:
        answer, (t0, t1) = answers[name], spans[name]
        edge = edge_ns(name, answer)
        runs[name] = Run(
            expected_bytes=answer["bytes"],
            counted_bytes=recording.log.bytes_between("gpu_rd", t0 - edge, t1 + edge)
            - statistics.mean(idle) * (t1 - t0 + 2 * edge) / 1e9,
            seconds=(t1 - t0) / 1e9,
            sweeps=answer.get("sweeps", 1),
            sweep_ms=answer.get("sweep_ms", 0),
            other_bytes_per_s=other_reads(recording.log, t0, t1),
            idle_bytes_per_s=idle,
            details={key: value for key, value in answer.items() if key not in REPORTED}
            | {"t0_ns": t0, "t1_ns": t1}
            | {"asked_bytes": recording.log.bytes_between("gpu_asked_rd", t0 - edge, t1 + edge)},
        )
    return runs


def other_reads(log: CounterLog, start_ns: int, end_ns: int) -> float:
    window = [(start_ns, end_ns)]
    return log.rate("total_rd", window) - log.rate("gpu_rd", window)


def is_quiet() -> bool:
    with record(INTERVAL_MS) as recording:
        start = time.monotonic_ns()
        time.sleep(0.25)
        end = time.monotonic_ns()
    return other_reads(recording.log, start, end) <= START_BELOW_BYTES_PER_S


def wait_until_quiet() -> None:
    deadline = time.monotonic() + QUIET_TIMEOUT_S
    while time.monotonic() < deadline:
        if is_quiet():
            return
    raise RuntimeError(f"other programs kept the memory busy for {QUIET_TIMEOUT_S} s")


@contextmanager
def display_on() -> Iterator[None]:
    """The display takes part in what the CPU cores and DRAM do, so it must not change midway."""
    # -d alone did not keep an external display on after -u had ended.
    process = subprocess.Popen(["/usr/bin/caffeinate", "-u", "-d", "-i", "-t", "14400"])
    time.sleep(10)
    try:
        yield
    finally:
        process.terminate()


@contextmanager
def load_program(command: Sequence[str] = LOAD) -> Iterator["subprocess.Popen[str]"]:
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        yield process
    finally:
        assert process.stdin is not None
        process.stdin.close()
        process.wait(timeout=10)


def ask(process: "subprocess.Popen[str]", command: str, run_ms: int = RUN_MS) -> dict[str, Any]:
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(f"{command} {run_ms}\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"the load stopped at: {command}")
    answer: dict[str, Any] = json.loads(line)
    return answer
