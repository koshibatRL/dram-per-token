"""Generate text through a local Ollama server and timestamp every token."""

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

HOST = "127.0.0.1:11434"


@dataclass(frozen=True)
class Generation:
    prompt_tokens: int
    token_ns: list[int]
    done_reason: str


def _alive() -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}/api/version", timeout=1):
            return True
    except (urllib.error.URLError, TimeoutError):
        return False


@contextmanager
def server() -> Iterator[None]:
    """Use the running server, or start one and stop only that one."""
    if _alive():
        yield
        return
    binary = shutil.which("ollama")
    if binary is None:
        raise RuntimeError("ollama is not installed")
    process = subprocess.Popen(
        [binary, "serve"],
        env={**os.environ, "OLLAMA_HOST": HOST},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(40):
            if _alive():
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("ollama did not start within 10 s")
        yield
    finally:
        process.terminate()
        process.wait(timeout=20)


def generate(model: str, prompt: str, tokens: int, context: int) -> Generation:
    body = {
        "model": model, "prompt": prompt, "stream": True, "keep_alive": "60s",
        "options": {"num_predict": tokens, "num_ctx": context, "temperature": 0.8, "seed": 1},
    }  # fmt: skip
    request = urllib.request.Request(
        f"http://{HOST}/api/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    token_ns: list[int] = []
    last: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            last = json.loads(line)
            if "error" in last:
                raise RuntimeError(last["error"])
            if not last.get("done"):
                token_ns.append(time.monotonic_ns())
    return Generation(last["prompt_eval_count"], token_ns, last.get("done_reason", "unknown"))
