"""Let llama.cpp answer prompts on request, and report what each answer took.

Arguments: the llama-server program and its options. They decide whether it uses drafts, and how
many, because this version cannot change that while it runs.
Commands on stdin: "KIND NUMBER MS", where KIND is
  answer  answers prompt NUMBER of prompts.py; MS is ignored. Whatever follows a slash in KIND is a
          label for the caller
  idle    nothing runs
The clock starts at the first token, so reading the prompt is not part of the measurement.
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import Any

from prompts import PROMPTS

ANSWER_TOKENS = 64
START_TIMEOUT_S = 120
PORT = 8931
# No network but this computer, and no writes outside the temporary folder.
SANDBOX = (
    '(version 1)(allow default)(deny network*)(allow network* (local ip "localhost:*"))'
    '(allow network* (remote ip "localhost:*"))'
    '(deny file-write*)(allow file-write* (subpath "/private/var/folders") (subpath "/dev"))'
)


class Server:
    def __init__(self, port: int) -> None:
        self.url = f"http://127.0.0.1:{port}"

    def post(self, path: str, body: dict[str, Any]) -> Iterator[bytes]:
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            yield from response

    def ready(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=1) as response:
                return response.status == 200
        except (urllib.error.URLError, TimeoutError):
            return False


@contextmanager
def start(program: str, *options: str) -> Iterator[Server]:
    server = Server(PORT)
    if server.ready():
        raise RuntimeError(f"port {PORT} is taken")
    process = subprocess.Popen(
        ["/usr/bin/sandbox-exec", "-p", SANDBOX, program, "--port", str(PORT), *options],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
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


def answer(server: Server, prompt: str) -> dict[str, Any]:
    body = {
        **{"prompt": prompt, "n_predict": ANSWER_TOKENS + 1, "temperature": 0, "stream": True},
        **{"cache_prompt": False, "return_tokens": True, "ignore_eos": True},
    }
    times: list[int] = []
    tokens: list[int] = []
    last: dict[str, Any] = {}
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
    timings = last["timings"]
    made = len(tokens) - 1  # the first one belongs to the prompt
    accepted = timings.get("draft_n_accepted", 0)
    return {
        "t0_ns": times[0],
        "t1_ns": times[-1],
        "warm": True,  # the GPU was reading the prompt until the clock started
        "bytes": 0,
        "sweeps": made,
        "sweep_ms": (times[-1] - times[0]) / 1e6 / made,
        "drafted": timings.get("draft_n", 0),
        "accepted": accepted,
        "checks": made - accepted,  # every check adds one token of its own
        "tokens": tokens,
        "times": times,
    }


def main() -> None:
    program, *options = sys.argv[1:]
    with start(program, *options) as server:
        texts = []
        for text in chain(*PROMPTS.values()):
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
            else:
                result = answer(server, texts[int(number)])
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
