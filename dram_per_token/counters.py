"""Run the sampler and integrate its cumulative counters over time windows."""

import bisect
import csv
import subprocess
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

ROOT = Path(__file__).resolve().parent.parent
SAMPLER = ROOT / "build" / "sampler"


class CounterError(RuntimeError):
    """The counter data cannot support the requested measurement."""


@dataclass(frozen=True)
class CounterLog:
    """Cumulative byte counters sampled at increasing times."""

    t_ns: list[int]
    columns: dict[str, list[int]]

    @classmethod
    def parse(cls, lines: Iterable[str]) -> "CounterLog":
        reader = csv.reader(lines)
        header = next(reader, None)
        if not header or header[:2] != ["t_ns", "call_ns"]:
            raise CounterError(f"unexpected sampler header: {header}")
        # A sampler stopped mid-write can leave one short final row.
        rows = [[int(v) for v in row] for row in reader if len(row) == len(header)]
        if len(rows) < 2:
            raise CounterError(f"only {len(rows)} samples")
        t_ns = [row[0] for row in rows]
        columns = {name: [row[i] for row in rows] for i, name in enumerate(header) if i >= 2}
        for name, values in {"t_ns": t_ns, **columns}.items():
            if any(b < a for a, b in zip(values, values[1:], strict=False)):
                raise CounterError(f"{name} went backwards")
        return cls(t_ns, columns)

    def bytes_between(self, column: str, start_ns: int, end_ns: int) -> float:
        """Bytes moved in the window, interpolating linearly between samples."""
        if not self.t_ns[0] <= start_ns < end_ns <= self.t_ns[-1]:
            raise CounterError(f"window {start_ns}-{end_ns} is not covered by the samples")
        values = self.columns[column]
        return self._at(values, end_ns) - self._at(values, start_ns)

    def rate(self, column: str, windows: Iterable[tuple[int, int]]) -> float:
        """Average bytes per second over several windows."""
        spans = list(windows)
        total = sum(self.bytes_between(column, a, b) for a, b in spans)
        return total / (sum(b - a for a, b in spans) / 1e9)

    def longest_gap_ns(self, start_ns: int, end_ns: int) -> int:
        """Longest time between neighbouring samples that touch the window."""
        first = max(bisect.bisect_right(self.t_ns, start_ns) - 1, 0)
        last = min(bisect.bisect_left(self.t_ns, end_ns), len(self.t_ns) - 1)
        times = self.t_ns[first : last + 1]
        return max((b - a for a, b in zip(times, times[1:], strict=False)), default=0)

    def _at(self, values: list[int], t: int) -> float:
        i = min(max(bisect.bisect_right(self.t_ns, t), 1), len(self.t_ns) - 1)
        t0, t1 = self.t_ns[i - 1], self.t_ns[i]
        if t1 == t0:
            return float(values[i])
        # Offset from the sample keeps precision: raw counters exceed 2**50.
        return values[i - 1] + (values[i] - values[i - 1]) * ((t - t0) / (t1 - t0))


@dataclass
class Recording:
    """Filled in when the sampler stops."""

    raw: str = ""
    _log: CounterLog | None = field(default=None, repr=False)

    @property
    def log(self) -> CounterLog:
        if self._log is None:
            self._log = CounterLog.parse(self.raw.splitlines())
        return self._log


def _drain(stream: IO[str], chunks: list[str], started: threading.Event) -> None:
    for line in stream:
        chunks.append(line)
        if len(chunks) == 2:  # the header and the first sample
            started.set()
    started.set()  # the sampler ended; do not leave record() waiting


@contextmanager
def record(interval_ms: float) -> Iterator[Recording]:
    """Sample the counters in the background, covering the whole block."""
    recording = Recording()
    process = subprocess.Popen(
        [str(SAMPLER), "--interval-ms", str(interval_ms), "--duration-s", "600"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None and process.stderr is not None
    chunks: list[str] = []
    started = threading.Event()
    # Drain stdout while the block runs, or the pipe fills and sampling stalls.
    drain = threading.Thread(target=_drain, args=(process.stdout, chunks, started))
    drain.start()
    started.wait(timeout=10)
    try:
        yield recording
    finally:
        process.terminate()  # the sampler takes one last sample before it exits
        drain.join()
        message = process.stderr.read().strip()
        code = process.wait()
        recording.raw = "".join(chunks)
    if code != 0:
        raise CounterError(message or f"sampler exited with {code}")
