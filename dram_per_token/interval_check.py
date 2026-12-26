"""Check that the sampling interval does not change the measured bytes per token."""

import json
import random
import statistics
import sys
import time
from pathlib import Path

from dram_per_token.counters import ROOT, record
from dram_per_token.environment import describe
from dram_per_token.ollama import generate, server

MODEL = "llama3.2:1b"
INTERVALS_MS = (5, 50)
REPEATS = 5
TOKENS = 256
PROMPT_WORDS = 200
CONTEXT = 2048
QUIET_S = 0.6
TOLERANCE = 0.02
WORDS = ["memory", "bank", "row", "column", "timing", "refresh", "channel", "buffer"]


def make_prompt(rng: random.Random, words: int) -> str:
    """Filler of a chosen length, then a request that makes the model write at length."""
    filler = " ".join(rng.choice(WORDS) for _ in range(words))
    return f"Ignore this list: {filler}\n\nWrite a very long and detailed story about a sailor."


def measure(interval_ms: int, prompt: str) -> dict[str, float]:
    with record(interval_ms) as recording:
        time.sleep(0.15)
        q0 = time.monotonic_ns()
        time.sleep(QUIET_S)
        q1 = time.monotonic_ns()
        run = generate(MODEL, prompt, TOKENS, CONTEXT)
        time.sleep(0.15)
        q2 = time.monotonic_ns()
        time.sleep(QUIET_S)
        q3 = time.monotonic_ns()
        time.sleep(0.12)
    if len(run.token_ns) < TOKENS // 2:
        raise RuntimeError(f"only {len(run.token_ns)} of {TOKENS} tokens ({run.done_reason})")
    log = recording.log
    # Skip the first tokens: the prompt is still being processed around them.
    start, end = run.token_ns[4], run.token_ns[-1]
    count = len(run.token_ns) - 5
    seconds = (end - start) / 1e9
    before = log.rate("total_rd", [(q0, q1)])
    after = log.rate("total_rd", [(q2, q3)])
    baseline = log.rate("total_rd", [(q0, q1), (q2, q3)])
    net = log.bytes_between("total_rd", start, end) - baseline * seconds
    return {
        "interval_ms": interval_ms,
        "gb_per_token": net / count / 1e9,
        "gpu_gb_per_token": log.bytes_between("gpu_rd", start, end) / count / 1e9,
        "tokens_per_s": count / seconds,
        "quiet_before_gb_s": before / 1e9,
        "quiet_after_gb_s": after / 1e9,
        "longest_gap_ms": log.longest_gap_ns(start, end) / 1e6,
    }


def main() -> int:
    rng = random.Random(0)
    order = [ms for _ in range(REPEATS) for ms in rng.sample(INTERVALS_MS, len(INTERVALS_MS))]
    with server():
        generate(MODEL, "warm up", 4, CONTEXT)
        runs = [measure(ms, make_prompt(rng, PROMPT_WORDS)) for ms in order]

    print("interval  GB/token  GPU GB/token  tok/s  quiet before/after GB/s  longest gap ms")
    for r in runs:
        print(
            f"{r['interval_ms']:5.0f} ms  {r['gb_per_token']:.4f}    {r['gpu_gb_per_token']:.4f}"
            f"       {r['tokens_per_s']:5.1f}  {r['quiet_before_gb_s']:.2f} / "
            f"{r['quiet_after_gb_s']:.2f}              {r['longest_gap_ms']:.1f}"
        )
    # Inference runs on the GPU, so its counter is free of what other programs do on the CPU.
    values = {
        ms: [r["gpu_gb_per_token"] for r in runs if r["interval_ms"] == ms] for ms in INTERVALS_MS
    }
    means = {ms: statistics.mean(v) for ms, v in values.items()}
    for ms, v in values.items():
        print(f"{ms} ms: mean {means[ms]:.4f} GB, CV {statistics.stdev(v) / means[ms]:.2%}")
    difference = means[INTERVALS_MS[0]] / means[INTERVALS_MS[1]] - 1
    passed = abs(difference) <= TOLERANCE
    print(
        f"\ndifference {difference:+.2%} (limit ±{TOLERANCE:.0%}): {'PASS' if passed else 'FAIL'}"
    )

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "interval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"environment": describe(), "runs": runs}, indent=1) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
