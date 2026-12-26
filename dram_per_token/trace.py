"""Write a timeline of drafting, checking and DRAM bandwidth that opens in ui.perfetto.dev."""

import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dram_per_token.counters import ROOT, CounterLog, record
from dram_per_token.measure import ask, load_program, wait_until_quiet
from dram_per_token.speculative import CURRENT, PAPER, SETUPS, command

INTERVAL_MS = 1
MARGIN_NS = 10_000_000  # the load leaves this much quiet time on both sides
PROMPT = 3
RUNS = ((PAPER, "t0", "no drafts"), (PAPER, "t4", "4 drafts"), (CURRENT, "t4", "4 drafts"))
TRACKS = {"GPU reads": "gpu_rd", "GPU writes": "gpu_wr"}

Span = tuple[str, int, int]


def spans(answer: Mapping[str, Any], drafting: bool) -> list[Span]:
    """Name, start and end of every step. A check starts when the drafts it needs are finished."""
    found: list[Span] = []
    before = int(answer["t0_ns"])
    for start, end in zip(answer["starts"], answer["ends"], strict=False):
        if drafting:
            found += [("draft", before, start), ("check", start, end)]
        else:
            found.append(("token", before, end))
        before = end
    return found


def events(
    pid: int, title: str, log: CounterLog, steps: Sequence[Span], end_ns: int
) -> list[dict[str, Any]]:
    """Trace events for one run, in microseconds after its start."""
    zero = steps[0][1] - MARGIN_NS
    last = end_ns + MARGIN_NS  # the plain generator works on a little after its last token
    out: list[dict[str, Any]] = [
        {"ph": "M", "pid": pid, "name": "process_name", "args": {"name": title}},
        {"ph": "M", "pid": pid, "name": "process_sort_index", "args": {"sort_index": pid}},
        {"ph": "M", "pid": pid, "tid": 1, "name": "thread_name", "args": {"name": "steps"}},
    ]
    for name, start, end in steps:
        read = log.bytes_between("gpu_rd", start, end)
        shown = {"GB read": round(read / 1e9, 3), "GB/s": round(read / (end - start), 1)}
        times = {"ts": (start - zero) / 1e3, "dur": (end - start) / 1e3}
        out.append({"ph": "X", "pid": pid, "tid": 1, "name": name, "args": shown} | times)
    for start, end in zip(log.t_ns, log.t_ns[1:], strict=False):
        if zero <= start and end <= last:
            for track, column in TRACKS.items():
                rate = log.bytes_between(column, start, end) / (end - start)
                counter = {"ph": "C", "pid": pid, "name": track}
                out.append(counter | {"ts": (start - zero) / 1e3, "args": {"GB/s": round(rate, 1)}})
    return out


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "timeline.json"
    trace: list[dict[str, Any]] = []
    for pid, (setup, kind, title) in enumerate(RUNS, 1):
        with load_program(command(*SETUPS[setup])) as model:
            assert model.stdout is not None
            model.stdout.readline()
            wait_until_quiet()
            with record(INTERVAL_MS) as recording:
                answer = ask(model, f"{kind} {PROMPT}")
        steps = spans(answer, drafting=kind != "t0")
        trace += events(pid, f"{setup}, {title}", recording.log, steps, int(answer["t1_ns"]))
        print(f"{setup}, {title}: {answer['sweep_ms']:.1f} ms per token")
        for name in dict.fromkeys(step[0] for step in steps):
            chosen = [(start, end) for step, start, end in steps if step == name][1:-1]
            ms = statistics.median((end - start) / 1e6 for start, end in chosen)
            speed = recording.log.rate("gpu_rd", chosen) / 1e9
            print(f"  {name}: {ms:5.1f} ms, {speed:5.1f} GB/s, {speed * ms / 1e3:.2f} GB")
    out.write_text(json.dumps({"traceEvents": trace, "displayTimeUnit": "ms"}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
