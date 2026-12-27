"""Where does the time of a mixture-of-experts model go when it checks drafts?

Three measurements, all of them if none is named:
  answers  watches an unmodified llama.cpp server while it answers, and divides the time between
           the model, the draft model and an idle GPU. The counters are not read meanwhile: that
           makes macOS move the server to slower cores
  steps    runs single steps in which the tokens choose the same experts or different ones
  experts  runs only the products with the experts
The criteria were fixed before the final run; see docs/specs.
"""

import json
import random
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.gguf_sizes import sizes, to_draft
from dram_per_token.measure import (
    CONTROL,
    IDLE,
    Ratio,
    Run,
    ask,
    counted_over_expected,
    is_quiet,
    load_program,
    measure_round,
    ratio,
    wait_until_quiet,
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
    picked,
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
UNWATCHED = " unwatched"
TICK_NS = 125 / 3  # of the CPU time that macOS reports
PAUSE_S = 0.2  # between two answers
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


def joined(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The times during which at least one of the command buffers ran."""
    found: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if found and start <= found[-1][1]:
            found[-1] = (found[-1][0], max(end, found[-1][1]))
        else:
            found.append((start, end))
    return found


def calls_of(spans: Sequence[Sequence[int]], origin_ns: int) -> list[Call]:
    def ms(time_ns: int) -> float:
        return round((time_ns - origin_ns) / 1e6, 4)

    # Only the draft model takes in rows of another context.
    draft = {record[2] for record in spans if record[0] == CALL and record[3] < 0}
    gpu: dict[int, list[tuple[int, int]]] = {}
    for kind, number, _, _, start, end in spans:
        if kind == BUFFER:
            gpu.setdefault(number, []).append((start, end))
    if 0 in gpu:
        raise RuntimeError("the GPU worked for something that is not a computation of the server")
    return [
        Call(
            *(context in draft, entries, ms(begin), ms(end)),
            [(ms(a), ms(b)) for a, b in joined(gpu.get(number, []))],
        )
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
    # The server starts the first check just before it sends the first token, so the times of a call
    # do not tell that check from the prompt before it.
    middles = [(call.gpu[0][0] + call.gpu[-1][1]) / 2 for call in calls if not call.drafting]
    checks = sum(0 < middle < end for middle in middles)
    idle = end - busy[True] - busy[False]
    return Parts(
        model=busy[False] / checks,
        draft=busy[True] / checks,
        preparing=preparing / checks,
        waiting=(idle - preparing) / checks,
        checks=checks,
    )


@dataclass(frozen=True)
class Answer:
    valid: bool  # other programs were quiet before and after
    ms: float  # from the first token to the last
    tokens: int  # after the first
    calls: list[Call]
    fast_cores: float  # share of the server's CPU time on performance cores
    ghz: float
    checks: int = 0  # by the server's own account
    text: list[int] = field(default_factory=list)  # the tokens


def watched(model: Model, drafts: int) -> list[str]:
    python, script, *rest = command(model, drafts)
    return [python, script, "--watch", *rest]


def collect_answers(setup: str) -> dict[str, list[Answer]]:
    """One answer to every prompt with every number of drafts, and some without watching."""
    model = SETUPS[setup]
    rng = random.Random(0)
    prompts = rng.sample(range(PROMPTS), PROMPTS)
    blocks = [prompts[at : at + AT_ONCE] for at in range(0, PROMPTS, AT_ONCE)]
    sessions = [(drafts, True, block) for drafts in DRAFTS for block in blocks]
    sessions += [(drafts, False, block) for drafts in (0, CHECK - 1) for block in blocks[:2]]
    rng.shuffle(sessions)
    answers: dict[str, list[Answer]] = {}
    for drafts, watch, block in sessions:
        load = watched(model, drafts) if watch else command(model, drafts)
        for prompt, answer in quiet_answers(load, block):
            name = name_of(drafts, prompt) + ("" if watch else UNWATCHED)
            answers.setdefault(name, []).append(answer)
    return answers


def quiet_answers(load: Sequence[str], prompts: Sequence[int]) -> list[tuple[int, Answer]]:
    """Asks a new server again until other programs are quiet before and after; returns it all."""
    answers = []
    for _ in range(MAX_SESSIONS):
        wait_until_quiet()
        found = {}
        with load_program(load) as program:
            assert program.stdout is not None
            if not program.stdout.readline():
                raise RuntimeError(f"the server did not start: {' '.join(load)}")
            for prompt in prompts:
                time.sleep(PAUSE_S)
                found[prompt] = read_answer(ask(program, f"answer {prompt}"))
        quiet = is_quiet()
        answers += [(prompt, replace(answer, valid=quiet)) for prompt, answer in found.items()]
        if quiet:
            return answers
    raise RuntimeError("other programs kept the memory busy")


def read_answer(answer: Mapping[str, Any]) -> Answer:
    cpu, start = answer["cpu"], int(answer["t0_ns"])
    calls = calls_of(answer["spans"], start) if "spans" in answer else []
    return Answer(
        valid=True,
        ms=(int(answer["t1_ns"]) - start) / 1e6,
        tokens=answer["sweeps"],
        calls=calls,
        fast_cores=cpu["fast_ticks"] / cpu["ticks"],
        ghz=cpu["cycles"] / (cpu["ticks"] * TICK_NS),
        checks=answer["checks"],
        text=answer["tokens"],
    )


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


@contextmanager
def step_program(setup: str) -> Iterator[list[str]]:
    """The histories are answers that the same model gave in moe.py."""
    answers = json.loads((ROOT / "results" / "moe.json").read_text())[setup]["runs"]
    texts = [answers[name_of(0, prompt)][0]["details"]["tokens"] for prompt in range(PROMPTS)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        file.write("".join(" ".join(map(str, text)) + "\n" for text in texts))
        file.flush()
        yield [str(ROOT / "build" / "moe_steps"), str(SETUPS[setup].large), file.name]


def collect_steps(setup: str) -> dict[str, list[Run]]:
    with step_program(setup) as load:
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


def report_answers(setup: str, saved: Mapping[str, Any]) -> bool:
    answers = {
        name: next(
            Answer(**{**each, "calls": [Call(**call) for call in each["calls"]]})
            for each in found
            if each["valid"]
        )
        for name, found in saved.items()
    }
    last = {k: [answers[name_of(k, p)] for p in range(PROMPTS)] for k in DRAFTS}
    parts = {k: [divide(answer.calls, answer.ms) for answer in last[k]] for k in DRAFTS}
    made = {
        k: [answer.tokens / part.checks for answer, part in zip(last[k], parts[k], strict=True)]
        for k in DRAFTS
    }
    plain = [name for name in answers if name.endswith(UNWATCHED)]
    changed = ratio([answers[n.removesuffix(UNWATCHED)].ms / answers[n].ms for n in plain], [1.0])
    print(f"time per answer, watched / not watched: {changed}, {len(plain)} answers")
    counted = json.loads((ROOT / "results" / "moe.json").read_text())[setup]["runs"]
    old = [
        answers[n].ms
        / answers[n].tokens
        / middle([r["sweep_ms"] for r in counted[n.removesuffix(UNWATCHED)] if r["valid"]])
        for n in plain
    ]
    print(f"time per token, not watched / while the bytes were counted (moe.py): {middle(old):.3f}")
    print("drafts  ms/check   model   draft  preparing  waiting  tokens/check  fast cores  GHz")
    for k in DRAFTS:
        names = ("total", "model", "draft", "preparing", "waiting")
        total, *each = (statistics.median(getattr(x, name) for x in parts[k]) for name in names)
        print(f"{k:6d}  {total:8.2f}  " + "  ".join(f"{value:6.2f}" for value in each), end="")
        print(f"  {middle(made[k]):.2f}  {middle([x.fast_cores for x in last[k]]):.2f}", end="")
        print(f"  {middle([x.ghz for x in last[k]]):.2f}")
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
        if part == "answers":
            continue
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
    if "answers" in saved:
        usable = report_answers(setup, saved["answers"]["runs"])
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
    setups, parts = picked(SETUPS, COLLECT)
    for setup in setups:
        for part in parts:
            environment = describe()
            runs = COLLECT[part](setup)
            rows = {n: [{"valid": r.valid, **asdict(r)} for r in rs] for n, rs in runs.items()}
            saved.setdefault(setup, {})[part] = {"environment": environment, "runs": rows}
            out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    return 0 if all([report(setup, saved[setup]) for setup in setups]) else 1


COLLECT: dict[str, Callable[[str], Mapping[str, Sequence[Run | Answer]]]] = {
    "answers": collect_answers,
    "steps": collect_steps,
    "experts": collect_experts,
}

if __name__ == "__main__":
    sys.exit(main())
