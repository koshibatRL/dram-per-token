"""When the GPU ran each command buffer of this process; see gpu_spans.m."""

import ctypes
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parent.parent / "build" / "libgpu_spans.dylib"
CAPACITY = 1 << 16
COLUMNS = ("committed_ns", "start_ns", "end_ns")  # the clock of time.monotonic_ns()

_library = ctypes.CDLL(str(LIBRARY))
_library.gpu_spans_take.restype = ctypes.c_int64
_library.gpu_spans_take.argtypes = [ctypes.c_void_p, ctypes.c_int64]
if _library.gpu_spans_install() != 0:
    raise RuntimeError("cannot watch the command buffers of this process")


def take() -> np.ndarray:
    """One row per command buffer that finished since the last call, with COLUMNS as columns."""
    rows = np.zeros((CAPACITY, len(COLUMNS)), np.int64)
    found = _library.gpu_spans_take(rows.ctypes.data, CAPACITY)
    if found > CAPACITY:
        raise RuntimeError(f"{found} command buffers, but only {CAPACITY} were kept")
    return rows[:found]


def busy_ns(spans: np.ndarray, start_ns: int, end_ns: int) -> int:
    """Time in the window during which at least one command buffer ran."""
    total, reached = 0, start_ns
    for _, start, end in spans[np.argsort(spans[:, 1])]:
        end = min(end, end_ns)
        if end > reached:
            total += end - max(start, reached)
            reached = end
    return int(total)
