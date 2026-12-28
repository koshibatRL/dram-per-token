"""Ask a llama-server many things that can end or change an answer, and print all that it says.

Arguments: a file for the log of the server, the llama-server program and its options. Two versions
that answer alike print the same line of JSON, an object with one entry for each conversation.
"""

import http.client
import json
import sys
from itertools import islice
from pathlib import Path
from typing import Any

from llama_load import PORT, Server, start

PATH = "/v1/chat/completions"
CAT = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
Message = dict[str, str]


def user(text: str) -> Message:
    return {"role": "user", "content": text}


def ask(server: Server, messages: str | list[Message], at_most: int, **more: Any) -> list[Any]:
    """The text, the thoughts, why it ended, the number of tokens, and how many were still known."""
    if isinstance(messages, str):
        messages = [user(messages)]
    body = {"messages": messages, "max_tokens": at_most, "temperature": 0} | more
    found = json.loads(b"".join(server.post(PATH, body)))
    choice = found["choices"][0]
    said = [choice["message"].get(key) or "" for key in ("content", "reasoning_content")]
    counts = [found["usage"]["completion_tokens"], found["timings"]["cache_n"]]
    return [*said, choice["finish_reason"], *counts, choice.get("logprobs")]


def listen(text: str, at_most: int, pieces: int | None = None) -> str:
    """What arrives while the server writes. After so many pieces, hang up."""
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    body = {"messages": [user(text)], "max_tokens": at_most, "temperature": 0, "stream": True}
    connection.request("POST", PATH, json.dumps(body), {"Content-Type": "application/json"})
    lines = (line for line in connection.getresponse() if line.startswith(b"data: {"))
    heard = ""
    for line in islice(lines, pieces):
        for choice in json.loads(line[6:])["choices"]:
            delta = choice["delta"]
            heard += (delta.get("reasoning_content") or "") + (delta.get("content") or "")
    connection.close()
    return heard


def conversations(server: Server) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for n in (1, 2, 7, 8, 9, 16, 17, 40):
        found[f"at most {n}"] = ask(server, "Tell me about the moon.", n)
    for stop in (".", ",", " the", "\n\n", "moon"):
        text = "Tell me about the moon in detail."
        found[f"until {stop!r}"] = ask(server, text, 200, stop=[stop])
    talk = [user("What is the largest planet? One short sentence.")]
    for more in ("And the smallest?", "How far apart are they?", "List their moons.", "Thanks!"):
        reply = ask(server, talk, 150)
        found[f"message {len(talk)}"] = reply
        talk += [{"role": "assistant", "content": reply[0]}, user(more)]
    found["piece by piece"] = listen("Write a limerick about a cat.", 120)
    essay = "Write a very long essay about trees."
    found["hung up"] = listen(essay, 1000, 30)[:20]  # how much arrives until then is chance
    found["after hanging up"] = ask(server, essay, 60)
    drawn = {"temperature": 0.8, "seed": 7}
    found["drawn"] = ask(server, "Name a color and say why.", 60, **drawn)
    colors = "Name ten colors."
    found["penalty"] = ask(server, colors, 60, repeat_penalty=1.3)
    found["bias"] = ask(server, colors, 60, logit_bias=[[42, -100]])
    shape = {"type": "json_schema", "json_schema": {"name": "cat", "schema": CAT}}
    found["schema"] = ask(server, "Describe a cat as JSON.", 100, response_format=shape)
    found["probabilities"] = ask(server, colors, 30, logprobs=True, top_logprobs=3)
    found["primes"] = ask(server, "List the first 60 prime numbers.", 300)
    story = "Write a very long story about a dragon."
    found["to the end of the context"] = ask(server, story, -1)
    return found


def shifted(server: Server) -> dict[str, Any]:
    """The server drops the older half of the context whenever it is full, and goes on."""
    story = "Write a very long story about a dragon."
    past = ask(server, story, 900)
    return {"past the context": past, "after that": ask(server, "Tell me about the moon.", 60)}


def main() -> None:
    log, program, *options = sys.argv[1:]
    with start(program, *options, log=Path(log)) as server:
        found = shifted(server) if "--context-shift" in options else conversations(server)
        print(json.dumps(found, ensure_ascii=False))


if __name__ == "__main__":
    main()
