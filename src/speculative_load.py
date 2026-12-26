"""Run steps of real models with mlx-lm on request and report exactly when they ran.

Arguments: the large model, the small model, and the bits per weight of the large one.
Commands on stdin: "KIND TOKENS MS", where KIND is
  verify  the large model takes TOKENS tokens in one pass, as when it checks TOKENS - 1 drafts
  plain   the large model generates TOKENS tokens one after another
  draft   the small model does the same
  k0      mlx-lm answers prompt number TOKENS with the large model alone; MS is ignored
  k1...   the same with speculative decoding and that many drafts
  t0...   the same as k0..., but waits for the drafts so that each step can be timed
  idle    nothing runs
  check   compares one pass over 2 to 7 tokens with one pass per token
"""

import json
import math
import sys
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import (
    generate_step,
    generation_stream,
    speculative_generate_step,
    wired_limit,
)
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

CONTEXT = 256
WARMUP_MS = 40  # the GPU clock settles within 20 ms on mains power
QUIET_S = 0.01  # nothing runs just before and after, so the counters settle
ANSWER_TOKENS = 64
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# From easy to hard to draft.
PROMPTS = (
    "Write the numbers from one to fifty in words, one per line.",
    "Write a Python function that reads a CSV file into a list of dictionaries, with a docstring.",
    "List the planets of the solar system with their diameters and distances from the sun.",
    "Explain to a student why DRAM has to be refreshed.",
    "What are the advantages and disadvantages of working from home?",
    "Describe how to make bread at home, step by step.",
    "Write a short story about a sailor who finds an old map.",
    "東京の冬の天気について、詳しく説明してください。",
)


def requantize(model: nn.Module, bits: int) -> None:
    """Store the same weights in another number of bits, without another download."""
    for module in model.modules():
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            parts = module.weight, module.scales, module.biases
            full = mx.dequantize(*parts, group_size=module.group_size, bits=module.bits)
            quantized = mx.quantize(full, group_size=module.group_size, bits=bits)
            module.weight, module.scales, module.biases = quantized
            module.bits = bits
            mx.eval(module.parameters())
    mx.clear_cache()


class Loaded:
    """A model whose KV cache holds CONTEXT tokens before and after every pass."""

    def __init__(self, path: str, bits: int | None = None) -> None:
        self.model, config = load_model(Path(path))
        if bits not in (None, config["quantization"]["bits"]):
            requantize(self.model, bits)
        self.cache = make_prompt_cache(self.model)
        mx.random.seed(0)
        tokens = mx.random.randint(0, 100_000, (CONTEXT + 16,))
        self.next = tokens[CONTEXT:]
        self.model(tokens[None, :CONTEXT], cache=self.cache)
        mx.eval([layer.state for layer in self.cache])
        # What one pass has to read: every weight once and the filled part of the KV cache.
        weights = nn.utils.tree_flatten(self.model.parameters())
        filled = [
            part for layer in self.cache for part in layer.state if isinstance(part, mx.array)
        ]
        self.cache_bytes = sum(part.nbytes for part in filled)
        self.pass_bytes = sum(part.nbytes for _, part in weights) + self.cache_bytes

    def step(self, tokens: mx.array) -> mx.array:
        """The same work as in mlx-lm: log probabilities for every token that was put in."""
        logits = self.model(tokens[None], cache=self.cache).squeeze(0)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def verify(self, count: int) -> None:
        mx.eval(mx.argmax(self.step(self.next[:count]), axis=-1))
        trim_prompt_cache(self.cache, count)

    def generate(self, count: int) -> None:
        """Queue each step before the previous one has finished, as mlx-lm does."""
        token = self.next[:1]
        for _ in range(count):
            token = mx.argmax(self.step(token), axis=-1)
            mx.async_eval(token)
        mx.eval(token)
        trim_prompt_cache(self.cache, count)


class Watched:
    """Hands every call on to the model unchanged and adds up what the passes have to read."""

    def __init__(self, loaded: Loaded, wait: bool) -> None:
        self.loaded, self.wait = loaded, wait
        self.passes, self.expected = 0, 0.0
        self.starts: list[int] = []

    def __call__(self, inputs: mx.array, cache: list[object]) -> mx.array:
        if self.wait:
            mx.eval(inputs)  # the drafts are finished once the checking pass can start
            self.starts.append(time.monotonic_ns())
        self.passes += 1
        weights = self.loaded.pass_bytes - self.loaded.cache_bytes
        self.expected += weights + self.loaded.cache_bytes * cache[0].offset / CONTEXT
        return self.loaded.model(inputs, cache=cache)

    def __getattr__(self, name: str) -> object:
        return getattr(self.loaded.model, name)


def answer(drafts: int, prompt: mx.array, wait: bool) -> dict[str, object]:
    """Let mlx-lm generate an answer; reading the prompt is not part of the measurement."""
    caches = []
    for loaded in (large, small):
        caches.append(make_prompt_cache(loaded.model))
        loaded.model(prompt[None, :-1], cache=caches[-1])
        mx.eval([layer.state for layer in caches[-1]])
    target, drafter = Watched(large, wait), Watched(small, False)
    options = {"max_tokens": ANSWER_TOKENS, "prompt_cache": caches[0]}
    if drafts:
        options |= {"num_draft_tokens": drafts, "prompt_cache": caches[0] + caches[1]}
        steps = speculative_generate_step(prompt[-1:], target, drafter, **options)
    else:
        steps = generate_step(prompt[-1:], target, **options)
    tokens, accepted, ends = [], 0, []
    time.sleep(QUIET_S)
    start = time.monotonic_ns()
    for token, _, *from_draft in steps:
        if len(ends) < len(target.starts):
            ends.append(time.monotonic_ns())
        tokens.append(int(token))
        accepted += sum(from_draft)
    mx.synchronize(generation_stream)
    end = time.monotonic_ns()
    time.sleep(QUIET_S)
    # The plain generator computes one token more than it hands out.
    made = len(tokens) if drafts else target.passes
    return {
        "t0_ns": start,
        "t1_ns": end,
        "bytes": target.expected + drafter.expected,
        "sweeps": made,
        "sweep_ms": (end - start) / 1e6 / made,
        "passes": target.passes,
        "drafted": drafter.passes,
        "accepted": accepted,
        "tokens": tokens,
        "starts": target.starts,
        "ends": ends,
    }


def run(
    action: Callable[[int], None], count: int, expected: int, milliseconds: float
) -> dict[str, object]:
    time.sleep(QUIET_S)
    marks = [time.monotonic_ns()]
    while marks[-1] - marks[0] < (WARMUP_MS + milliseconds) * 1e6:
        action(count)
        marks.append(time.monotonic_ns())
    settled = np.diff([mark for mark in marks if mark - marks[0] >= WARMUP_MS * 1e6])
    time.sleep(QUIET_S)
    return {
        "t0_ns": marks[0],
        "t1_ns": marks[-1],
        "bytes": expected * (len(marks) - 1),
        "sweeps": len(marks) - 1,
        "sweep_ms": float(np.median(settled)) / 1e6 if len(settled) else math.nan,  # interrupted
    }


def idle(milliseconds: float) -> dict[str, object]:
    start = time.monotonic_ns()
    time.sleep(milliseconds / 1e3)
    return {"t0_ns": start, "t1_ns": time.monotonic_ns(), "bytes": 0}


def check(loaded: Loaded) -> dict[str, object]:
    """Largest difference between one pass over several tokens and one pass per token."""
    worst = 0.0
    single = []
    for position in range(7):
        single.append(loaded.step(loaded.next[position : position + 1]))
        mx.eval(single[-1])
    trim_prompt_cache(loaded.cache, 7)
    want = mx.concatenate(single)
    for count in (2, 3, 5, 7):
        got = loaded.step(loaded.next[:count])
        error = mx.abs(got - want[:count]).max() / mx.abs(want[:count]).max()
        worst = max(worst, float(error))
        trim_prompt_cache(loaded.cache, count)
    return {"worst_error": worst}


large = Loaded(sys.argv[1], int(sys.argv[3]))
small = Loaded(sys.argv[2])
tokenizer = Tokenizer.from_file(str(Path(sys.argv[1]) / "tokenizer.json"))
prompts = [mx.array(tokenizer.encode(CHAT.format(prompt)).ids) for prompt in PROMPTS]
ready = {"mlx": mx.__version__, "mlx_lm": version("mlx-lm")}
ready |= {"large": large.pass_bytes, "small": small.pass_bytes}
with wired_limit(large.model):
    for drafts in (0, 4, 6):
        answer(drafts, prompts[0], wait=False)  # the first use of a kernel includes building it
    print(json.dumps(ready), flush=True)
    for line in sys.stdin:
        kind, amount, duration = line.split()
        count, milliseconds = int(amount), float(duration)
        if kind[0] in "kt" and kind[1:].isdigit():
            result = answer(int(kind[1:]), prompts[count], wait=kind[0] == "t")
        elif kind == "verify":
            result = run(large.verify, count, large.pass_bytes, milliseconds)
        elif kind == "plain":
            result = run(large.generate, count, count * large.pass_bytes, milliseconds)
        elif kind == "draft":
            result = run(small.generate, count, count * small.pass_bytes, milliseconds)
        else:
            result = idle(milliseconds) if kind == "idle" else check(large)
        print(json.dumps(result), flush=True)
