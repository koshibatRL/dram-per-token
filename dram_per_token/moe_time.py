"""Where does the time of a mixture-of-experts model go when it checks drafts?

Three measurements, all of them if none is named:
  answers  watches an unmodified llama.cpp server while it answers, and divides the time between
           the model, the draft model and an idle GPU
  steps    runs single steps in which the tokens choose the same experts or different ones
  experts  runs only the products with the experts
The criteria were fixed before the final run; see docs/specs.
"""

import json
import random
import statistics
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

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
    ratio,
    within,
)
from dram_per_token.moe import (
    AT_ONCE,
    DRAFTS,
    MAX_SESSIONS,
    PROMPTS,
    SETUPS,
    Model,
    by_kind,
    command,
    name_of,
)

CALL, BUFFER = 1, 2  # kinds of records; see src/llama_spans.m
STEP_MS = 150
CASES = range(0, PROMPTS, 2)  # answers whose beginnings the steps continue
TOKENS = (2, 4, 8)
STEPS = ("same 1", *(f"{kind} {n}" for n in TOKENS for kind in ("same", "different", "next")))
EXPERTS = (*(f"{kind} {n}" for n in (1, 2, 3, 4, 8) for kind in ("same", "different", "once")),)
ROUNDS = 5  # of the products with the experts
CHECK = 4  # tokens in a check with three drafts, the default of llama.cpp
MIN_MORE_BYTES = 1.5  # different experts against the same ones, or the comparison says nothing
MAX_CHANGE = 0.05  # of the time per token by watching the server
PARTS = ("SMALL", "A PART", "MOST OF IT")
SPEEDS = ("STILL SLOWER", "UNDECIDED", "FASTER")
UNCLEAR = ("UNDECIDED", "NEARLY IN PROPORTION")

Runs = Mapping[str, Sequence[Run]]


@dataclass(frozen=True)
class Call:
    """One computation of the server; times in ms since the first token."""

    drafting: bool
    entries: int  # tokens, or minus the number of rows that the draft model takes in
    begin: float
    end: float
    gpu: list[tuple[float, float]]


@dataclass(frozen=True)
class Parts:
    """Milliseconds per check."""

    model: float
    draft: float
    preparing: float  # the GPU is idle while the CPU prepares its work
    waiting: float  # the GPU is idle for any other reason
    checks: int

    @property
    def idle(self) -> float:
        return self.preparing + self.waiting

    @property
    def total(self) -> float:
        return self.model + self.draft + self.idle


def calls_of(spans: Sequence[Sequence[int]], origin_ns: int) -> list[Call]:
    def ms(time_ns: int) -> float:
        return round((time_ns - origin_ns) / 1e6, 4)

    # Only the draft model takes in rows of another context.
    draft = {record[2] for record in spans if record[0] == CALL and record[3] < 0}
    gpu: dict[int, list[tuple[float, float]]] = {}
    for kind, number, _, _, start, end in spans:
        if kind == BUFFER:
            gpu.setdefault(number, []).append((ms(start), ms(end)))
    if 0 in gpu:
        raise RuntimeError("the GPU worked for something that is not a computation of the server")
    return [
        Call(context in draft, entries, ms(begin), ms(end), sorted(gpu.get(number, [])))
        for kind, number, context, entries, begin, end in sorted(spans, key=lambda r: r[1])
        if kind == CALL
    ]


def overlap(spans: Sequence[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in spans)


def divide(calls: Sequence[Call], end: float) -> Parts:
    """Every moment between the first and the last token belongs to exactly one part."""
    busy = {True: 0.0, False: 0.0}
    preparing = 0.0
    reached = 0.0
    computing = [(call.begin, call.end) for call in calls]
    buffers = sorted((a, b, call.drafting) for call in calls for a, b in call.gpu)
    for begin, finish, drafting in [*buffers, (end, end, False)]:
        begin, finish = min(begin, end), min(finish, end)
        if begin > reached:
            preparing += overlap(computing, reached, begin)
        if finish > reached:
            busy[drafting] += finish - max(begin, reached)
            reached = finish
    checks = sum(not call.drafting and 0 < call.begin < end for call in calls)
    idle = end - busy[True] - busy[False]
    return Parts(
        model=busy[False] / checks,
        draft=busy[True] / checks,
        preparing=preparing / checks,
        waiting=(idle - preparing) / checks,
        checks=checks,
    )


def parts_of(run: Run) -> Parts:
    calls = [Call(**call) for call in run.details["calls"]]
    return divide(calls, run.seconds * 1e3)


def watched(model: Model, drafts: int) -> list[str]:
    python, script, *rest = command(model, drafts)
    return [python, script, "--watch", *rest]


def collect_answers(setup: str) -> dict[str, list[Run]]:
    """One quiet answer to every prompt with every number of drafts."""
    model = SETUPS[setup]
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {}
    with load_program() as control:
        for _ in range(MAX_SESSIONS):
            for drafts in rng.sample(DRAFTS, len(DRAFTS)):
                names = (name_of(drafts, prompt) for prompt in range(PROMPTS))
                missing = [n for n in names if not any(run.valid for run in runs.get(n, []))]
                if not missing:
                    continue
                rng.shuffle(missing)
                with load_program(watched(model, drafts)) as program:
                    assert program.stdout is not None
                    if not program.stdout.readline():
                        raise RuntimeError(f"the server with {drafts} drafts did not start")
                    for at in range(0, len(missing), AT_ONCE):
                        some = missing[at : at + AT_ONCE]
                        programs = dict.fromkeys((*some, *IDLE), program) | {CONTROL: control}
                        for name, run in measure_round(programs, [*some, CONTROL], rng).items():
                            if name != CONTROL:
                                spans = run.details.pop("spans")
                                found = calls_of(spans, run.details["t0_ns"])
                                run.details["calls"] = [asdict(call) for call in found]
                            runs.setdefault(name, []).append(run)
    return runs


def collect_rounds(load: Sequence[str], rounds: Sequence[Sequence[str]]) -> dict[str, list[Run]]:
    rng = random.Random(0)
    runs: dict[str, list[Run]] = {}
    with load_program() as control, load_program(load) as program:
        assert program.stdout is not None
        if not program.stdout.readline():
            raise RuntimeError(f"did not start: {load[0]}")
        for names in rounds:
            programs = dict.fromkeys((*names, *IDLE), program) | {CONTROL: control}
            for _ in range(MAX_SESSIONS):
                found = measure_round(programs, [*names, CONTROL], rng, STEP_MS)
                for name, run in found.items():
                    runs.setdefault(name, []).append(run)
                if all(run.valid for run in found.values()):
                    break
    return runs


def collect_steps(setup: str) -> dict[str, list[Run]]:
    """The histories are answers that the same model gave in moe.py."""
    answers = json.loads((ROOT / "results" / "moe.json").read_text())[setup]["runs"]
    texts = [answers[name_of(0, prompt)][0]["details"]["tokens"] for prompt in range(PROMPTS)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        file.write("".join(" ".join(map(str, text)) + "\n" for text in texts))
        file.flush()
        load = [str(ROOT / "build" / "moe_steps"), str(SETUPS[setup].large), file.name]
        return collect_rounds(load, [[f"{step} {text}" for step in STEPS] for text in CASES])


def collect_experts(setup: str) -> dict[str, list[Run]]:
    load = [str(ROOT / "build" / "experts"), str(SETUPS[setup].large)]
    return collect_rounds(load, [[f"{step} 0" for step in EXPERTS]] * ROUNDS)


def gpu_ms(run: Run) -> float:
    return float(run.details["gpu_ms"])


def read_gb(run: Run) -> float:
    return run.counted_bytes / run.sweeps / 1e9


def middle(values: Sequence[float]) -> float:
    return statistics.median(values)


def verdict(found: Ratio, limits: tuple[float, float], words: tuple[str, str, str]) -> str:
    """The first word below the first limit, the last one above the second, else the middle one."""
    if found.high < limits[0]:
        return words[0]
    return words[2] if found.low > limits[1] else words[1]


def report_answers(setup: str, runs: Runs) -> bool:
    prompts = range(PROMPTS)
    last = {k: [runs[name_of(k, p)][-1] for p in prompts] for k in DRAFTS}
    parts = {k: [parts_of(run) for run in last[k]] for k in DRAFTS}
    made = {
        k: [run.sweeps / part.checks for run, part in zip(last[k], parts[k], strict=True)]
        for k in DRAFTS
    }
    before = json.loads((ROOT / "results" / "moe.json").read_text())[setup]["runs"]
    changed = by_kind(
        [
            last[k][p].sweep_ms
            / statistics.median(r["sweep_ms"] for r in before[name_of(k, p)] if r["valid"])
            for p in prompts
            for k in DRAFTS
        ]
    )
    print(f"time per token, watched / not watched (moe.py): {changed}")
    print("drafts  ms/check   model   draft  preparing  waiting  tokens/check  GB/check")
    for k in DRAFTS:
        names = ("total", "model", "draft", "preparing", "waiting")
        total, *each = (statistics.median(getattr(x, name) for x in parts[k]) for name in names)
        read = [run.counted_bytes / x.checks for run, x in zip(last[k], parts[k], strict=True)]
        print(f"{k:6d}  {total:8.2f}  " + "  ".join(f"{value:6.2f}" for value in each), end="")
        print(f"  {statistics.median(made[k]):.2f}  {statistics.median(read) / 1e9:.3f}")
    for k in DRAFTS[1:]:
        print(f"{k} drafts, share of the additional time per check:")
        pairs = list(zip(parts[0], parts[k], strict=True))
        for name in ("model", "draft", "idle"):
            share = by_kind(
                [
                    (getattr(new, name) - getattr(one, name)) / (new.total - one.total)
                    for one, new in pairs
                ]
            )
            print(f"  {name:5s} {share} {verdict(share, (0.1, 0.5), PARTS)}")
        without = {
            "a draft model": [new.total - new.draft for _, new in pairs],
            "additional waiting": [new.total - new.idle + one.idle for one, new in pairs],
        }
        for what, left in without.items():
            speed = by_kind(
                [
                    one.total * tokens / ms
                    for (one, _), tokens, ms in zip(pairs, made[k], left, strict=True)
                ]
            )
            print(f"  speed without {what}: {speed} {verdict(speed, (1, 1), SPEEDS)}")
    return within(changed, MAX_CHANGE)


def report_steps(setup: str, runs: Runs) -> bool:
    def values(step: str, of: Callable[[Run], float]) -> list[float]:
        return [of(runs[f"{step} {text}"][-1]) for text in CASES]

    gpu = {step: values(step, gpu_ms) for step in STEPS}
    read = {step: values(step, read_gb) for step in STEPS}
    print("whole steps   GPU ms  GB read  experts multiplied  different ones")
    for step in STEPS:
        shared = [runs[f"{step} {text}"][-1].details["shared"] for text in CASES]
        products = statistics.mean(sum(n * x for n, x in enumerate(each, 1)) for each in shared)
        print(f"{step:12s}  {middle(gpu[step]):6.2f}  {middle(read[step]):7.3f}", end="")
        print(f"  {products:18.0f}  {statistics.mean(map(sum, shared)):14.0f}")
    usable = True
    for n in TOKENS:
        own = (gpu["same 1"], gpu[f"same {n}"], gpu[f"different {n}"])
        more = [b / a for a, b in zip(read[f"same {n}"], read[f"different {n}"], strict=True)]
        share = ratio([(c - b) / (c - a) for a, b, c in zip(*own, strict=True)], [1.0])
        print(f"{n} tokens: different experts read {middle(more):.2f} times the bytes of the same")
        print(f"  ones, and need {share} of the additional time", end=" ")
        if n < CHECK:
            print("(not judged: they read little more)")
            continue
        usable = usable and ratio(more, [1.0]).low > MIN_MORE_BYTES
        print(verdict(share, (0.25, 0.5), ("NOT DRAM", "BOTH", "DRAM")))
    model = SETUPS[setup]
    print(f"one token should read {sizes(model.large).per_token / 1e9:.3f} GB; three drafts add")
    print(f"  {to_draft(model.small, model.large, CHECK - 1) / 1e9:.3f} GB to 'next {CHECK}'")
    return usable


def report_experts(runs: Runs, steps: Runs) -> bool:
    gpu = {step: [gpu_ms(run) for run in runs[f"{step} 0"]] for step in EXPERTS}
    print("only the experts  GPU ms  GB read")
    for step in EXPERTS:
        read = [read_gb(run) for run in runs[f"{step} 0"]]
        print(f"{step:16s}  {middle(gpu[step]):6.2f}  {middle(read):7.3f}")
    for n in (CHECK, TOKENS[-1]):
        longer = ratio(gpu[f"different {n}"], gpu["different 1"])
        print(f"{n} tokens take {longer} times as long as one", end=" ")
        print(verdict(longer, (0.75 * n, 0.75 * n), ("LESS THAN IN PROPORTION", *UNCLEAR)))
        own = middle(gpu[f"different {n}"]) - middle(gpu["different 1"])
        whole = [
            gpu_ms(steps[f"next {n} {text}"][-1]) - gpu_ms(steps[f"same 1 {text}"][-1])
            for text in CASES
        ]
        share = ratio([own / value for value in whole], [1.0])
        print(f"  share of the additional GPU time of the model: {share}", end=" ")
        print(verdict(share, (0.5, 0.5), ("NOT MOST OF IT", "UNDECIDED", "MOST OF IT")))
    return True


def report(setup: str, saved: Mapping[str, Any]) -> bool:
    print(f"\n== {setup}")
    runs: dict[str, dict[str, list[Run]]] = {}
    for part, found in saved.items():
        everything = {
            name: [Run(**{k: v for k, v in run.items() if k != "valid"}) for run in each]
            for name, each in found["runs"].items()
        }
        runs[part] = {name: [r for r in each if r.valid] for name, each in everything.items()}
        checked = counted_over_expected(runs[part][CONTROL])
        dropped = sum(not run.valid for each in everything.values() for run in each)
        print(f"{part}: {found['environment']['power']}, {dropped} runs dropped;", end=" ")
        print(f"our own load: counted/calculated {checked}")
        if not all(runs[part].values()) or not within(checked):
            print("INVALID: too few quiet runs, or the counted bytes are off")
            return False
    usable = True
    if "answers" in runs:
        usable = report_answers(setup, runs["answers"])
        print("" if usable else "INVALID: watching changes the speed")
    if "steps" in runs:
        usable = report_steps(setup, runs["steps"]) and usable
        print("" if usable else "INVALID: the experts hardly differ, or see above")
        if "experts" in runs:
            usable = report_experts(runs["experts"], runs["steps"]) and usable
    return usable


def main() -> int:
    """Arguments: names of models and of measurements."""
    out = ROOT / "results" / "moe_time.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    setups = [name for name in SETUPS if name in sys.argv[1:]] or list(SETUPS)
    parts = [name for name in COLLECT if name in sys.argv[1:]] or list(COLLECT)
    for setup in setups:
        for part in parts:
            environment = describe()
            runs = COLLECT[part](setup)
            rows = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
            saved.setdefault(setup, {})[part] = {"environment": environment, "runs": rows}
            out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    return 0 if all([report(setup, saved[setup]) for setup in setups]) else 1


COLLECT: dict[str, Callable[[str], dict[str, list[Run]]]] = {
    "answers": collect_answers,
    "steps": collect_steps,
    "experts": collect_experts,
}

if __name__ == "__main__":
    sys.exit(main())
