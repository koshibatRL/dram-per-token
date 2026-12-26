"""Estimate the bandwidth at which the KV cache is read during generation.

Every token reads all weights plus the filled part of the KV cache. The weights and any fixed
overhead do not depend on the context, so the extra time and the extra bytes of a longer context
belong to the KV cache: bandwidth = extra bytes / extra time.
"""

import json
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from dram_per_token.counters import ROOT, record
from dram_per_token.environment import describe
from dram_per_token.interval_check import WORDS
from dram_per_token.measure import MAX_OTHER_BYTES_PER_S, other_reads, wait_until_quiet
from dram_per_token.ollama import generate, server

MODEL = "llama3.2:1b"
FILLER_WORDS = (250, 5000, 10000, 15000)
RUNS_PER_STOP = 2  # on the way up and again on the way down
MAX_ATTEMPTS = 4
TOKENS = 160
CONTEXT = 16384
INTERVAL_MS = 5
STOP_ABOVE = 0.90


@dataclass(frozen=True)
class Run:
    cells: float
    bytes_per_token: float
    seconds_per_token: float
    gpu_writes_per_token: float
    other_bytes_per_s: float

    @property
    def valid(self) -> bool:
        return self.other_bytes_per_s <= MAX_OTHER_BYTES_PER_S


def marginal_bandwidth(runs: Sequence[Run]) -> float:
    """Bytes per second for the part of the traffic that grows with the context."""
    cells = [run.cells for run in runs]
    extra_bytes = statistics.linear_regression(cells, [run.bytes_per_token for run in runs]).slope
    extra_time = statistics.linear_regression(cells, [run.seconds_per_token for run in runs]).slope
    return extra_bytes / extra_time


def confidence_interval(groups: Sequence[Sequence[Run]], draws: int = 4000) -> tuple[float, float]:
    """95% bootstrap interval, resampling the runs within each context length."""
    rng = random.Random(0)
    estimates = sorted(
        marginal_bandwidth([run for group in groups for run in rng.choices(group, k=len(group))])
        for _ in range(draws)
    )
    return estimates[int(draws * 0.025)], estimates[int(draws * 0.975)]


def measure(filler: Sequence[str], words: int) -> Run:
    # The shared prefix lets the server reuse the KV cache instead of redoing the whole prompt.
    prompt = " ".join(filler[:words]) + "\n\nWrite a very long and detailed story about a sailor."
    wait_until_quiet()
    with record(INTERVAL_MS) as recording:
        run = generate(MODEL, prompt, TOKENS, CONTEXT)
    if len(run.token_ns) < TOKENS // 2:
        raise RuntimeError(f"only {len(run.token_ns)} of {TOKENS} tokens ({run.done_reason})")
    start, end, count = run.token_ns[4], run.token_ns[-1], len(run.token_ns) - 5
    return Run(
        cells=run.prompt_tokens + len(run.token_ns) / 2,
        bytes_per_token=recording.log.bytes_between("gpu_rd", start, end) / count,
        seconds_per_token=(end - start) / 1e9 / count,
        gpu_writes_per_token=recording.log.bytes_between("gpu_wr", start, end) / count,
        other_bytes_per_s=other_reads(recording.log, start, end),
    )


def main() -> int:
    peak = json.loads((ROOT / "results" / "gpu_peak.json").read_text())
    environment = describe()
    rng = random.Random(0)
    filler = [rng.choice(WORDS) for _ in range(max(FILLER_WORDS))]
    attempts: dict[int, list[Run]] = {words: [] for words in FILLER_WORDS}
    with server():
        measure(filler, FILLER_WORDS[0])
        # Up, then down, so that slow drift does not look like a context effect.
        for words in (*FILLER_WORDS, *FILLER_WORDS[::-1]):
            for _ in range(RUNS_PER_STOP):
                for _ in range(MAX_ATTEMPTS):
                    attempts[words].append(measure(filler, words))
                    if attempts[words][-1].valid:
                        break

    everything = [run for runs in attempts.values() for run in runs]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "kv_bandwidth.json"
    report: dict[str, object] = {
        "environment": environment,
        "runs": [asdict(run) | {"valid": run.valid} for run in everything],
    }
    out.write_text(json.dumps(report, indent=1) + "\n")

    groups = {words: [run for run in runs if run.valid] for words, runs in attempts.items()}
    usable = [run for runs in groups.values() for run in runs]
    print(
        f"{len(everything) - len(usable)} of {len(everything)} runs repeated: other programs busy"
    )
    if any(len(runs) < 2 * RUNS_PER_STOP for runs in groups.values()):
        print("too few quiet runs; try again when the machine is idle")
        return 1

    print("KV cells   GB/token   ms/token (min-max)         GB/s overall")
    for runs in groups.values():
        ms = [run.seconds_per_token * 1e3 for run in runs]
        gb = statistics.median(run.bytes_per_token for run in runs) / 1e9
        middle = statistics.median(ms)
        cells = statistics.mean(run.cells for run in runs)
        print(
            f"{cells:8.0f}   {gb:.4f}     {middle:6.3f} ({min(ms):.3f}-{max(ms):.3f})"
            f"      {gb / middle * 1e3:6.1f}"
        )
    kv = marginal_bandwidth(usable) / 1e9
    low, high = (bound / 1e9 for bound in confidence_interval(list(groups.values())))
    top = peak["peak_gb_per_s"]
    print(f"\nKV read bandwidth: {kv:.1f} GB/s, 95% interval {low:.1f}-{high:.1f}")
    print(
        f"GPU peak: {top:.1f} GB/s -> KV reaches {kv / top:.0%} ({low / top:.0%}-{high / top:.0%})"
    )
    if low / top >= STOP_ABOVE:
        verdict = "little room: stop"
    elif high / top < STOP_ABOVE:
        verdict = "room to improve: continue"
    else:
        verdict = "undecided: the interval includes the limit"
    print(f"limit {STOP_ABOVE:.0%} -> {verdict}")

    report |= {"gpu_peak_gb_per_s": top, "kv_gb_per_s": kv, "interval_gb_per_s": [low, high]}
    out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
