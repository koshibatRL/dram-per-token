"""Does drafting pay for real mixture-of-experts models in llama.cpp, and what does it read?

A model of this kind reads only the experts that its tokens choose. Tokens checked together choose
different ones, so a check reads more than one token does. The criteria were fixed before the first
run; see docs/specs.
"""

import json
import random
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.gguf_sizes import sizes, to_draft
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    Ratio,
    Run,
    counted_over_expected,
    load_program,
    measure_round,
    within,
)

SERVER = ROOT / "build" / "llama.cpp" / "build" / "bin" / "llama-server"
MODELS = ROOT / "build" / "models"
DRAFTS = (0, 1, 3, 7)  # per check; 3 is llama.cpp's default, 7 what the draft models are made for
KINDS = 8  # of prompts, four each
PROMPTS = 32
SESSIONS = 3  # of every number of drafts, in a new random order each time
MAX_SESSIONS = 6
AT_ONCE = 8  # prompts between two looks at the idle machine


@dataclass(frozen=True)
class Model:
    large: Path
    small: Path


SETUPS = {
    "LFM2.5-8B-A1B": Model(
        MODELS / "LFM2.5-8B-A1B" / "LFM2.5-8B-A1B-Q4_K_M.gguf",
        MODELS / "LFM2.5-8B-A1B" / "LFM2.5-8B-A1B-DSpark-Q8_0.gguf",
    ),
    "MiniCPM5-15B-A2.5B": Model(
        MODELS / "MiniCPM5-15B-A2.5B" / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        MODELS / "MiniCPM5-15B-A2.5B" / "MiniCPM5-15B-A2.5B-DSpark.gguf",
    ),
}
Runs = Mapping[str, Sequence[Run]]


def command(model: Model, drafts: int) -> list[str]:
    options = ["-m", str(model.large), "-ngl", "99", "-c", "2048", "-np", "1", "--offline"]
    options += ["--no-webui"]
    if drafts:
        options += ["-md", str(model.small), "--spec-type", "draft-dspark"]
        options += ["--spec-draft-n-max", str(drafts)]
    return [sys.executable, str(ROOT / "src" / "llama_load.py"), str(SERVER), *options]


def picked(*groups: Iterable[str]) -> list[list[str]]:
    """What the arguments name of every group, or all of a group they do not mention."""
    known = [list(group) for group in groups]
    if unknown := set(sys.argv[1:]) - {name for group in known for name in group}:
        raise SystemExit(f"unknown arguments: {', '.join(sorted(unknown))}; known: {known}")
    return [[name for name in group if name in sys.argv[1:]] or group for group in known]


def name_of(drafts: int, prompt: int) -> str:
    return f"answer/{drafts} {prompt}"


def by_kind(values: Sequence[float], draws: int = 4000) -> Ratio:
    """The median over all prompts; the interval draws whole kinds of prompts, not single ones."""
    rng = random.Random(0)
    each = len(values) // KINDS
    kinds = [values[i * each : (i + 1) * each] for i in range(KINDS)]
    drawn = sorted(
        statistics.median(value for kind in rng.choices(kinds, k=KINDS) for value in kind)
        for _ in range(draws)
    )
    return Ratio(statistics.median(values), drawn[int(draws * 0.025)], drawn[int(draws * 0.975)])


def judge(found: Ratio, below: str, above: str) -> str:
    if found.high < 1:
        return below
    return above if found.low > 1 else "UNDECIDED"


def collect(model: Model) -> dict[str, list[Run]]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {}
    with load_program() as control:
        for _ in range(MAX_SESSIONS):
            for drafts in rng.sample(DRAFTS, len(DRAFTS)):
                missing = [
                    name
                    for name in (name_of(drafts, prompt) for prompt in range(PROMPTS))
                    if sum(run.valid for run in runs.get(name, [])) < SESSIONS
                ]
                if not missing:
                    continue
                rng.shuffle(missing)
                with load_program(command(model, drafts)) as program:
                    assert program.stdout is not None
                    if not program.stdout.readline():
                        raise RuntimeError(f"the server with {drafts} drafts did not start")
                    for at in range(0, len(missing), AT_ONCE):
                        names = missing[at : at + AT_ONCE]
                        programs = dict.fromkeys((*names, *IDLE), program) | {CONTROL: control}
                        for name, run in measure_round(programs, [*names, CONTROL], rng).items():
                            runs.setdefault(name, []).append(run)
    return runs


def report(model: Model, runs: Runs) -> None:
    def values(drafts: int, value: Callable[[Run], float]) -> list[float]:
        found = (runs[name_of(drafts, prompt)] for prompt in range(PROMPTS))
        return [statistics.median(map(value, each)) for each in found]

    large = sizes(model.large)
    ms = {k: values(k, lambda run: run.sweep_ms) for k in DRAFTS}
    read = {k: values(k, lambda run: run.counted_bytes / run.sweeps) for k in DRAFTS}
    one = by_kind([value / large.per_token for value in read[0]])
    print(f"one token at a time reads {one} of what its own experts and the rest hold")
    print("drafts  accepted  tokens/check  GB/token  ms/token  experts read per check, estimated")
    for k in DRAFTS:
        found = [run for prompt in range(PROMPTS) for run in runs[name_of(k, prompt)]]
        drafted, accepted, checks = (
            sum(run.details[key] for run in found) for key in ("drafted", "accepted", "checks")
        )
        made = sum(run.sweeps for run in found)
        drafting = to_draft(model.small, model.large, k) if k else 0
        beyond = [
            (run.counted_bytes / run.details["checks"] - large.rest - drafting)
            / (large.experts * large.used_share)
            for run in found
        ]
        print(
            f"{k:6d}  {f'{accepted / drafted:.0%}' if k else '':>8s}  {made / checks:12.2f}"
            f"  {statistics.median(read[k]) / 1e9:8.3f}  {statistics.median(ms[k]):8.2f}"
            f"  {statistics.median(beyond):6.2f} times one token's"
        )
    for k in DRAFTS[1:]:
        speed = [base / new for base, new in zip(ms[0], ms[k], strict=True)]
        less = [new / base for base, new in zip(read[0], read[k], strict=True)]
        faster, reads = by_kind(speed), by_kind(less)
        print(
            f"{k} drafts: speed {faster} {judge(faster, 'SLOWER', 'FASTER')}"
            f" ({sum(value > 1 for value in speed)} of {PROMPTS} prompts faster);"
            f" bytes {reads} {judge(reads, 'READS LESS', 'READS MORE')}"
        )


def main() -> int:
    environment = describe()
    out = ROOT / "results" / "moe.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    status = 0
    for setup in sys.argv[1:] or SETUPS:
        runs = collect(SETUPS[setup])
        rows = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
        saved[setup] = {"environment": environment, "runs": rows}
        out.write_text(json.dumps(saved) + "\n")
        tried = [run for found in runs.values() for run in found]
        valid = {name: [run for run in found if run.valid] for name, found in runs.items()}
        print(f"\n== {setup}; {environment['power']}, display {environment['display']}, ", end="")
        print(f"{sum(not run.valid for run in tried)} of {len(tried)} runs dropped")
        checked = counted_over_expected(valid[CONTROL])
        print(f"our own load: counted/calculated {checked}")
        if any(len(found) < SESSIONS for found in valid.values()) or not within(checked):
            print("INVALID: too few quiet runs, or the counted bytes are off")
            status = 1
            continue
        report(SETUPS[setup], valid)
    return status


if __name__ == "__main__":
    sys.exit(main())
