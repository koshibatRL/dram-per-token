"""Write a timeline of a mixture-of-experts model that opens in ui.perfetto.dev.

It shows when the llama.cpp server computes, when the GPU works for the target model and for the
draft model, and how fast the GPU reads and writes DRAM meanwhile. One answer for every model,
without drafts and with three, with the kernels of llama.cpp and with ours. This is for looking,
not for measuring: reading the counters every millisecond can slow the server down.
"""

import gzip
import json
import sys
from collections.abc import Sequence
from typing import Any

from dram_per_token.counters import ROOT, CounterLog, record
from dram_per_token.kernels import BUILDS
from dram_per_token.measure import ask, load_program, wait_until_quiet
from dram_per_token.moe import SERVER, SETUPS, picked
from dram_per_token.moe_time import CHECK, Call, calls_of, middle, watched

INTERVAL_MS = 1
MARGIN_NS = 5_000_000  # shown before the first token and after the last
PROMPT = 3
CPU, GPU = 1, 2  # rows of the timeline
TRACKS = {"GPU reads DRAM": "gpu_rd", "GPU writes DRAM": "gpu_wr"}

Event = dict[str, Any]


def name_of_call(call: Call) -> str:
    if call.entries < 0:
        return "draft model, takes in what the target model computed"
    if call.drafting:
        return "draft model, makes drafts"
    return "target model, 1 token" if call.entries == 1 else f"target model, {call.entries} tokens"


def events(
    pid: int, title: str, log: CounterLog, calls: Sequence[Call], start_ns: int, end_ns: int
) -> list[Event]:
    """Trace events of one answer, in microseconds after the start of the picture."""
    zero, last = start_ns - MARGIN_NS, end_ns + MARGIN_NS

    def about(kind: str, tid: int, **args: Any) -> Event:
        return {"ph": "M", "pid": pid, "tid": tid, "name": kind, "args": args}

    def span(tid: int, name: str, begin: int, end: int, **args: Any) -> Event:
        times = {"ts": (begin - zero) / 1e3, "dur": (end - begin) / 1e3}
        return {"ph": "X", "pid": pid, "tid": tid, "name": name, "args": args} | times

    out = [
        about("process_name", 0, name=title),
        about("process_sort_index", 0, sort_index=pid),
        about("thread_name", CPU, name="llama_process on the CPU"),
        about("thread_name", GPU, name="GPU"),
    ]
    for call in calls:
        begin, end = (start_ns + round(ms * 1e6) for ms in (call.begin, call.end))
        if begin < zero or end > last:
            continue
        out.append(span(CPU, name_of_call(call), begin, end))
        for gpu in call.gpu:
            begin, end = (start_ns + round(ms * 1e6) for ms in gpu)
            if zero <= begin < end <= last:
                read = log.bytes_between("gpu_rd", begin, end)
                shown = {"GB read": round(read / 1e9, 3), "GB/s": round(read / (end - begin), 1)}
                out.append(span(GPU, name_of_call(call), begin, end, **shown))
    for begin, end in zip(log.t_ns, log.t_ns[1:], strict=False):
        if zero <= begin < end <= last:
            for track, column in TRACKS.items():
                rate = log.bytes_between(column, begin, end) / (end - begin)
                counter = {"ph": "C", "pid": pid, "name": track, "args": {"GB/s": round(rate, 1)}}
                out.append(counter | {"ts": (begin - zero) / 1e3})
    return out


def main() -> int:
    """Arguments: names of models."""
    trace: list[Event] = []
    (setups,) = picked(SETUPS)
    runs = [(setup, k, kernels) for setup in setups for k in (0, CHECK - 1) for kernels in BUILDS]
    for pid, (setup, drafts, kernels) in enumerate(runs, 1):
        server = str(BUILDS[kernels].libraries / SERVER.name)
        load = [server if x == str(SERVER) else x for x in watched(SETUPS[setup], drafts)]
        with load_program(load) as program:
            assert program.stdout is not None
            if not program.stdout.readline():
                raise RuntimeError("the server did not start")
            ask(program, f"answer {PROMPT + 1}")  # the first answer of a server can be slower
            wait_until_quiet()
            with record(INTERVAL_MS) as recording:
                answer = ask(program, f"answer {PROMPT}")
        start, end = int(answer["t0_ns"]), int(answer["t1_ns"])
        title = f"{kernels}, {drafts or 'no'} drafts, {setup}"
        calls = calls_of(answer["spans"], start)
        trace += events(pid, title, recording.log, calls, start, end)
        print(f"{title}: {(end - start) / 1e6 / answer['sweeps']:.1f} ms per token")
        for name in dict.fromkeys(map(name_of_call, calls)):
            found = [call for call in calls if name_of_call(call) == name and call.begin > 0]
            if found:
                ms = middle([sum(b - a for a, b in call.gpu) for call in found])
                print(f"  {name}: {len(found)} times, the GPU worked {ms:.1f} ms each time")
    text = json.dumps({"traceEvents": trace, "displayTimeUnit": "ms"}, separators=(",", ":"))
    # A fixed time in the header keeps equal traces equal.
    data = gzip.compress(text.encode(), mtime=0)
    (ROOT / "results" / "timeline.json.gz").write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
