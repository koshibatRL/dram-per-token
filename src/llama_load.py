"""Let llama.cpp answer prompts on request, and report what each answer took.

Arguments: the llama-server program and its options. They decide whether it uses drafts, and how
many, because this version cannot change that while it runs. With --watch in front of them, the
answers also say when the server computed something and when the GPU ran it; see llama_spans.m.
With --wide, the prompts are those of prompts_wide.txt instead of prompts.py, followed by those of
prompts_short.txt. The model always takes the most likely token, unless the options of the server
give a temperature.
Commands on stdin: "KIND NUMBER MS", where KIND is
  answer  answers prompt NUMBER with 65 tokens; MS is ignored.
  whole   the same, but the model ends the answer, after at most MS tokens
  tokens  nothing runs; the answer is what the model reads for prompt NUMBER
  idle    nothing runs
Whatever follows a slash in KIND is a label for the caller.
The clock starts at the first token, so reading the prompt is not part of the measurement.
"""

import ctypes
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain, takewhile
from pathlib import Path
from typing import Any

from prompts import PROMPTS

WATCHER = Path(__file__).resolve().parent.parent / "build" / "libllama_spans.dylib"
WIDE = Path(__file__).resolve().parent / "prompts_wide.txt"
SHORT = WIDE.with_name("prompts_short.txt")
RECORD = struct.Struct("<6q")  # see llama_spans.m
LATE_S = 0.03  # the last records of an answer arrive after its last token
ANSWER_TOKENS = 64
START_TIMEOUT_S = 120
PORT = 8931
# No network but this computer, and no writes outside the temporary folder.
SANDBOX = (
    '(version 1)(allow default)(deny network*)(allow network* (local ip "localhost:*"))'
    '(allow network* (remote ip "localhost:*"))'
    '(deny file-write*)(allow file-write* (subpath "/private/var/folders") (subpath "/dev"))'
)


_proc = ctypes.CDLL("/usr/lib/libproc.dylib")


def cpu_use(process: int) -> dict[str, int]:
    """CPU time in ticks and cycles so far; `fast` counts only the performance cores."""
    # struct rusage_info_v6 of sys/resource.h: 16 bytes of identity, then 64-bit numbers
    words = (ctypes.c_uint64 * 64)()
    if _proc.proc_pid_rusage(process, 6, words) != 0:
        raise RuntimeError("cannot read the CPU time of the server")
    values = words[2:]
    return {
        "ticks": values[0] + values[1],
        "fast_ticks": values[36] + values[37],
        "cycles": values[30],
    }


def peak_bytes(process: int) -> int:
    """The most memory it had for itself so far; the file of the model does not count."""
    words = (ctypes.c_uint64 * 64)()
    if _proc.proc_pid_rusage(process, 6, words) != 0:
        raise RuntimeError("cannot read the memory of the server")
    return words[2 + 28]


class Watched:
    """Collects what the library inside the server writes into a pipe."""

    def __init__(self) -> None:
        self.reads, self.writes = os.pipe()
        self.records: list[tuple[int, ...]] = []
        threading.Thread(target=self._collect, daemon=True).start()

    def environment(self) -> list[str]:
        """Set by env inside the sandbox, because macOS clears such variables on the way there."""
        return [
            "/usr/bin/env",
            f"DYLD_INSERT_LIBRARIES={WATCHER}",
            f"LLAMA_SPANS_FD={self.writes}",
        ]

    def _collect(self) -> None:
        with os.fdopen(self.reads, "rb") as stream:
            while data := stream.read(RECORD.size):
                self.records.append(RECORD.unpack(data))

    def take(self) -> list[tuple[int, ...]]:
        time.sleep(LATE_S)
        found, self.records = self.records, []
        return found


class Server:
    def __init__(self, port: int, watched: Watched | None) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self.watched = watched
        self.process = 0
        self.choice: dict[str, Any] = {"temperature": 0}  # how to choose a token

    def post(self, path: str, body: dict[str, Any]) -> Iterator[bytes]:
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            yield from response

    def ready(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=1) as response:
                return bool(response.status == 200)
        except (urllib.error.URLError, TimeoutError):
            return False


@contextmanager
def start(
    program: str, *options: str, watch: bool = False, log: Path | None = None
) -> Iterator[Server]:
    watched = Watched() if watch else None
    server = Server(PORT, watched)
    if server.ready():
        raise RuntimeError(f"port {PORT} is taken")
    process = subprocess.Popen(
        [
            *("/usr/bin/sandbox-exec", "-p", SANDBOX),
            *(watched.environment() if watched else []),
            *(program, "--port", str(PORT), *options),
        ],
        stdout=subprocess.DEVNULL,
        stderr=log.open("w") if log else subprocess.DEVNULL,
        pass_fds=(watched.writes,) if watched else (),
    )
    server.process = process.pid
    try:
        deadline = time.monotonic() + START_TIMEOUT_S
        while not server.ready():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"llama-server did not start: {' '.join(options)}")
            time.sleep(0.2)
        yield server
    finally:
        process.terminate()
        process.wait(timeout=30)


def answer(server: Server, prompt: str, at_most: int = 0) -> dict[str, Any]:
    """With `at_most`, the model may end the answer, and the server counts along; see `progress`."""
    body = {
        **{"prompt": prompt, "n_predict": at_most or ANSWER_TOKENS + 1, **server.choice},
        **{"cache_prompt": False, "return_tokens": True, "stream": True},
        **{"ignore_eos": not at_most, "timings_per_token": bool(at_most)},
    }
    times: list[int] = []
    tokens: list[int] = []
    progress: list[list[int]] = []  # tokens made and drafted when a piece of text arrives
    text = ""
    thought = 0  # tokens until the model stops thinking
    last: dict[str, Any] = {}
    if server.watched:
        server.watched.take()
    before = cpu_use(server.process)
    asked = time.monotonic_ns()
    for line in server.post("/completion", body):
        if not line.startswith(b"data: "):
            continue
        now = time.monotonic_ns()
        last = json.loads(line[6:])
        if "error" in last:
            raise RuntimeError(last["error"])
        if not last["stop"]:
            times.append(now)
            tokens += last["tokens"]
            if at_most:
                so_far = last["timings"]
                progress.append([so_far["predicted_n"], so_far.get("draft_n", 0)])
                text += last["content"]
                if not thought and "</think>" in text:
                    thought = so_far["predicted_n"]
    done = time.monotonic_ns()
    used = {key: value - before[key] for key, value in cpu_use(server.process).items()}
    timings = last["timings"]
    made = len(tokens) - 1  # the first one belongs to the prompt
    accepted = timings.get("draft_n_accepted", 0)
    watched = {"spans": server.watched.take()} if server.watched else {}
    return {
        "t0_ns": times[0],
        "t1_ns": times[-1],
        "asked_ns": asked,
        "done_ns": done,
        "peak_bytes": peak_bytes(server.process),
        "warm": True,  # the GPU was reading the prompt until the clock started
        "bytes": 0,
        "sweeps": made,
        "sweep_ms": (times[-1] - times[0]) / 1e6 / made,
        "drafted": timings.get("draft_n", 0),
        "accepted": accepted,
        "checks": made - accepted,  # every check adds one token of its own
        "tokens": tokens,
        "times": times,
        "timings": timings,
        "cpu": used,
        "progress": progress,
        "thought": thought,
        "ended": last["stop_type"] == "eos",
        **watched,
    }


def wide_prompts() -> list[str]:
    lines = WIDE.read_text().splitlines()
    return [line for line in lines if not line.startswith("# ")]


def short_prompts() -> list[str]:
    return SHORT.read_text().splitlines()


def main() -> None:
    flags = set(takewhile(lambda word: word in ("--watch", "--wide"), sys.argv[1:]))
    program, *options = sys.argv[1 + len(flags) :]
    with start(program, *options, watch="--watch" in flags) as server:
        if "--temp" in options:
            server.choice = {}
        texts = []
        chosen = [wide_prompts(), short_prompts()] if "--wide" in flags else PROMPTS.values()
        for text in chain(*chosen):
            messages = [{"role": "user", "content": text}]
            reply = b"".join(server.post("/apply-template", {"messages": messages}))
            texts.append(json.loads(reply)["prompt"])
        for text in texts[:3]:  # the first use of a kernel includes building it
            answer(server, text)
        print(json.dumps({"program": Path(program).name}), flush=True)
        for line in sys.stdin:
            what, number, milliseconds = line.split()
            if what == "idle":
                begin = time.monotonic_ns()
                time.sleep(float(milliseconds) / 1e3)
                result = {"t0_ns": begin, "t1_ns": time.monotonic_ns(), "bytes": 0}
            elif what == "tokens":
                body = {"content": texts[int(number)], "add_special": True, "parse_special": True}
                result = json.loads(b"".join(server.post("/tokenize", body)))
            else:
                at_most = int(milliseconds) if what == "whole" else 0
                result = answer(server, texts[int(number)], at_most)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
