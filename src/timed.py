"""Repeat a step for a while and report exactly when it ran; shared by the load programs."""

import math
import time
from collections.abc import Callable

import numpy as np

import gpu_spans

WARMUP_MS = 40  # the GPU clock settles within 20 ms on mains power
QUIET_S = 0.01  # nothing runs just before and after, so the counters settle


def run(
    action: Callable[[int], None], count: int, expected: int, milliseconds: float
) -> dict[str, object]:
    time.sleep(QUIET_S)
    gpu_spans.take()  # forget what ran before
    marks = [time.monotonic_ns()]
    while marks[-1] - marks[0] < (WARMUP_MS + milliseconds) * 1e6:
        action(count)
        marks.append(time.monotonic_ns())
    settled = [mark for mark in marks if mark - marks[0] >= WARMUP_MS * 1e6]
    steps = np.diff(settled)
    time.sleep(QUIET_S)
    spans = gpu_spans.take()
    busy = [gpu_spans.busy_ns(spans, *step) for step in zip(settled, settled[1:], strict=False)]
    return {
        "t0_ns": marks[0],
        "t1_ns": marks[-1],
        "bytes": expected * (len(marks) - 1),
        "sweeps": len(marks) - 1,
        "sweep_ms": float(np.median(steps)) / 1e6 if len(steps) else math.nan,  # interrupted
        "gpu_ms": float(np.median(busy)) / 1e6 if busy else math.nan,  # the GPU was running
    }


def idle(milliseconds: float) -> dict[str, object]:
    start = time.monotonic_ns()
    time.sleep(milliseconds / 1e3)
    return {"t0_ns": start, "t1_ns": time.monotonic_ns(), "bytes": 0}
