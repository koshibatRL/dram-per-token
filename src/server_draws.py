"""Ask a llama-server for tokens drawn at random in many ways, and print all that it says.

Arguments: a file for the log of the server, the llama-server program and its options. Two versions
that draw alike print the same line of JSON, an object with one entry for each question.
"""

import json
import sys
from pathlib import Path
from typing import Any

from llama_load import Server, start
from server_answers import Message, ask, user

# all settings that llama_chain_draw() knows, the makers' and unusual ones
IN_A_ROW: dict[str, dict[str, Any]] = {
    "of llama.cpp": {},
    "of LFM2.5": {"temperature": 0.2, "top_k": 80, "repeat_penalty": 1.05},
    "of MiniCPM5, thinking": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0},
    "of MiniCPM5": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0,
        "presence_penalty": 1.5,
    },
    "hot": {"temperature": 1.5, "top_p": 1.0, "min_p": 0.0},
    "wide": {"temperature": 1.0, "top_k": 100, "top_p": 0.99, "min_p": 0.0},
    "strong penalties": {"repeat_penalty": 1.5, "repeat_last_n": 10, "frequency_penalty": 0.3},
    "short memory": {"repeat_penalty": 1.2, "repeat_last_n": 3},
    "penalty without chance": {"temperature": 0.0, "repeat_penalty": 1.1},
    "top 1": {"top_k": 1},
}
# and some that it must leave alone
ONE_AT_A_TIME: dict[str, dict[str, Any]] = {
    "all words": {"top_k": 0},
    "DRY": {"dry_multiplier": 0.5},
    "long memory": {"repeat_penalty": 1.1, "repeat_last_n": 200},
    "negative penalty": {"presence_penalty": -0.5},
    "temperature first": {"samplers": ["temperature", "top_k", "top_p"]},
    "bias": {"logit_bias": [[42, -100]]},
    "on the GPU": {"backend_sampling": True},
}
QUESTIONS = {
    "color": "Name a color and say why.",
    "story": "Write a short story about a lighthouse.",
    "primes": "List the first 40 prime numbers.",
}


def draws(server: Server) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, settings in (IN_A_ROW | ONE_AT_A_TIME).items():
        about = {"temperature": 0.8, "seed": 5} | settings
        for what, question in QUESTIONS.items():
            found[f"{name}: {what}"] = ask(server, question, 110, **about)
        story = QUESTIONS["story"]
        found[f"{name}: until 'the'"] = ask(server, story, 110, stop=["the"], **about)
    talk: list[Message] = [user("Suggest a name for a boat.")]
    for more in ("Another one?", "Which is better?", "Thanks!"):
        reply = ask(server, talk, 150, temperature=0.8, seed=len(talk))
        found[f"message {len(talk)}"] = reply
        talk += [{"role": "assistant", "content": reply[0]}, user(more)]
    story = "Write a very long story about a dragon."
    found["to the end of the context"] = ask(server, story, -1, temperature=0.8, seed=1)
    return found


def main() -> None:
    log, program, *options = sys.argv[1:]
    with start(program, *options, log=Path(log)) as server:
        print(json.dumps(draws(server), ensure_ascii=False))


if __name__ == "__main__":
    main()
