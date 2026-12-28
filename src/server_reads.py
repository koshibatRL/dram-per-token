"""Let a llama-server read prompts of many lengths, and print how long each took.

Arguments: a number that sets where the prompts begin and their order, the llama-server program and
its options. The prompts are pieces of prompts_wide.txt. Every answer is one token long.
"""

import json
import random
import sys
from pathlib import Path
from typing import Any

from llama_load import WIDE, Server, start

TIMES = {128: 8, 512: 4, 2048: 2}  # how often a start of the server reads a prompt of this length


def read(server: Server, prompt: list[int]) -> dict[str, Any]:
    body = {"prompt": prompt, "n_predict": 1, "temperature": 0, "ignore_eos": True}
    reply = b"".join(server.post("/completion", body | {"cache_prompt": False}))
    found = json.loads(reply)["timings"]
    if found["prompt_n"] != len(prompt):
        raise RuntimeError(f"the server read {found['prompt_n']} of {len(prompt)} tokens")
    return {"tokens": len(prompt), "ms": found["prompt_ms"]}


def main() -> None:
    number, program, *options = sys.argv[1:]
    rng = random.Random(int(number))
    with start(program, *options) as server:
        words = b"".join(server.post("/tokenize", {"content": Path(WIDE).read_text()}))
        text = json.loads(words)["tokens"]
        for length in TIMES:  # the first use of a kernel includes building it
            read(server, text[-length:])
        lengths = [length for length, times in TIMES.items() for _ in range(times)]
        rng.shuffle(lengths)
        begins = [rng.randrange(len(text) - length) for length in lengths]
        found = [read(server, text[at : at + n]) for at, n in zip(begins, lengths, strict=True)]
        print(json.dumps(found), flush=True)


if __name__ == "__main__":
    main()
