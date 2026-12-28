"""Let a llama-server write long texts for a while. All we want is what it notes in a file.

Arguments: a number that sets where in prompts_wide.txt the texts begin, the number of tokens to
write, the llama-server program and its options.
"""

import json
import random
import sys
from pathlib import Path

from llama_load import WIDE, start

BEGINNING = 64  # tokens to continue
AT_MOST = 1024  # tokens of a text


def main() -> None:
    number, tokens, program, *options = sys.argv[1:]
    rng = random.Random(int(number))
    with start(program, *options) as server:
        words = b"".join(server.post("/tokenize", {"content": Path(WIDE).read_text()}))
        text = json.loads(words)["tokens"]
        made = 0
        while made < int(tokens):
            at = rng.randrange(len(text) - BEGINNING)
            body = {"prompt": text[at : at + BEGINNING], "n_predict": AT_MOST, "temperature": 0}
            reply = b"".join(server.post("/completion", body | {"cache_prompt": False}))
            made += json.loads(reply)["tokens_predicted"]


if __name__ == "__main__":
    main()
