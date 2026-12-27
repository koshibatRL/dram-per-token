"""How much faster do few-token kernels make a mixture-of-experts model in llama.cpp?

Compares llama.cpp with the same version plus src/llama_kernels.patch. The patch changes how the
GPU multiplies a matrix in Q4_K or Q6_K with single tokens, not the weights or their format.
Four measurements, all of them if none is named:
  check    compares the products with exact ones
  answers  lets the server answer prompts, with different numbers of drafts
  steps    runs single steps and counts what they read from DRAM
  experts  runs only the products with the experts, with the weights in other places
The criteria were fixed before the final run; see docs/specs.
"""

import json
import random
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.expert_format import AS_IN_FILE, CACHED, LAYERS, ORDERS, SAME, judge_order
from dram_per_token.measure import CONTROL, Ratio, Run, counted_over_expected, ratio, within
from dram_per_token.moe import (
    AT_ONCE,
    DRAFTS,
    PROMPTS,
    SERVER,
    SETUPS,
    by_kind,
    command,
    name_of,
    picked,
)
from dram_per_token.moe_time import (
    CASES,
    SPEEDS,
    Answer,
    collect_rounds,
    gpu_ms,
    middle,
    quiet_answers,
    read_gb,
    step_program,
    verdict,
)

REPLACED = ("mv", "ids")  # what kernel_check calls the products of the kernels in our patches


@dataclass(frozen=True)
class Build:
    """One version of llama.cpp."""

    libraries: Path  # and its server
    programs: Path = ROOT / "build"  # ours, compiled with the headers of that version
    replaced: tuple[str, ...] = REPLACED
    reads_like: tuple[str, ...] | None = None  # what it must read as much as; all, if not named
    settings: tuple[str, ...] = ()  # environment variables, NAME=VALUE


Builds = Mapping[str, Build]

BUILDS = {
    "llama.cpp": Build(SERVER.parent),
    "ours": Build(ROOT / "build" / "llama.cpp-kernels" / "build" / "bin"),
}
STEPS = ("same 1", "next 2", "next 4", "next 8")
SESSIONS = 4  # of each kind, for steps and experts
TOKENS = (1, 4)
KINDS = (AS_IN_FILE, *ORDERS, CACHED, "q4_K", "q4_0")
MAX_ERROR = 1e-4  # of one element, relative to the typical one

Rows = dict[str, list[dict[str, Any]]]


def with_build(build: Build, program: str, *arguments: str) -> list[str]:
    """`env` sets the variable, because macOS clears it for programs of the system."""
    path = str(build.programs / Path(program).name)
    variables = [f"DYLD_LIBRARY_PATH={build.libraries}", *build.settings]
    return ["/usr/bin/env", *variables, path, *arguments]


def neighbors(builds: Builds) -> list[tuple[str, str]]:
    """What to compare: each version with the one before it, and the last with the first."""
    names = list(builds)
    return [*pairwise(names), *([(names[0], names[-1])] if len(names) > 2 else [])]


def collect_check(builds: Builds, _: str) -> Rows:
    found: Rows = {}
    for kernels, build in builds.items():
        load = with_build(build, "kernel_check")
        out = subprocess.run(load, check=True, capture_output=True, text=True).stdout
        found[kernels] = [json.loads(line) for line in out.splitlines()]
    return found


def collect_answers(builds: Builds, setup: str) -> Rows:
    rng = random.Random(0)
    prompts = rng.sample(range(PROMPTS), PROMPTS)
    blocks = [prompts[at : at + AT_ONCE] for at in range(0, PROMPTS, AT_ONCE)]
    sessions = [(kernels, k, block) for kernels in builds for k in DRAFTS for block in blocks]
    rng.shuffle(sessions)
    found: Rows = {}
    for kernels, drafts, block in sessions:
        server = str(builds[kernels].libraries / SERVER.name)
        load = [server if part == str(SERVER) else part for part in command(SETUPS[setup], drafts)]
        for prompt, answer in quiet_answers(load, block):
            found.setdefault(f"{kernels} {name_of(drafts, prompt)}", []).append(asdict(answer))
    return found


def collect_in_turns(
    builds: Builds, load: Sequence[str], sessions: Sequence[Sequence[Sequence[str]]]
) -> Rows:
    """Every session, a list of rounds, runs with all builds, in random order."""
    rng = random.Random(0)
    found: Rows = {}
    for rounds in sessions:
        for kernels in rng.sample(list(builds), len(builds)):
            for name, runs in collect_rounds(with_build(builds[kernels], *load), rounds).items():
                rows = found.setdefault(f"{kernels} {name}", [])
                rows += [asdict(run) | {"valid": run.valid} for run in runs]
    return found


def collect_steps(builds: Builds, setup: str) -> Rows:
    rounds = [[f"{step} {text}" for step in STEPS] for text in CASES]
    with step_program(setup) as load:
        return collect_in_turns(builds, load, [rounds[at::SESSIONS] for at in range(SESSIONS)])


def collect_experts(builds: Builds, setup: str) -> Rows:
    load = ["experts", str(SETUPS[setup].large), str(LAYERS)]
    twice = [[f"{kind} {n} 0" for n in TOKENS for kind in KINDS]] * 2
    return collect_in_turns(builds, load, [twice] * SESSIONS)


def report_check(builds: Builds, rows: Rows) -> bool:
    exact = True
    for kernels, found in rows.items():
        for each in found:
            ours = each["kernels"] in builds[kernels].replaced
            print(
                f"{kernels}: {each['type']}, {each['shapes']} shapes for {each['kernels']},",
                end=" ",
            )
            print("which we replace," if ours else "not ours,", end=" ")
            print(f"largest error of one element {each['worst']:.1e}")
            exact = exact and (not ours or each["worst"] <= MAX_ERROR)
    return exact


def report_answers(builds: Builds, rows: Rows) -> bool:
    answers = {n: next(Answer(**x) for x in found if x["valid"]) for n, found in rows.items()}

    def all_of(kernels: str, drafts: int) -> list[Answer]:
        return [answers[f"{kernels} {name_of(drafts, prompt)}"] for prompt in range(PROMPTS)]

    def speed(new: Sequence[Answer], old: Sequence[Answer]) -> Ratio:
        pairs = zip(new, old, strict=True)
        return by_kind([(b.ms / b.tokens) / (a.ms / a.tokens) for a, b in pairs])

    def same_text(some: Sequence[Answer], others: Sequence[Answer]) -> int:
        return sum(a.text == b.text for a, b in zip(some, others, strict=True))

    def judged(found: Ratio) -> str:
        return f"{found} {verdict(found, (1, 1), SPEEDS)}"

    print("kernels        drafts  ms/token  tokens/check  text as without drafts  fast cores")
    for kernels in builds:
        for k in DRAFTS:
            mine = all_of(kernels, k)
            print(f"{kernels:13s}  {k:6d}  {middle([x.ms / x.tokens for x in mine]):8.2f}", end="")
            print(f"  {middle([x.tokens / x.checks for x in mine]):12.2f}", end="")
            print(f"  {same_text(mine, all_of(kernels, 0)):15d} of {PROMPTS}", end="")
            print(f"  {middle([x.fast_cores for x in mine]):10.2f}")
    for before, after in neighbors(builds):
        for k in DRAFTS:
            new, old = all_of(after, k), all_of(before, k)
            print(f"{k} drafts, speed, {after} / {before}: {judged(speed(new, old))};", end=" ")
            print(f"same text {same_text(new, old)} of {PROMPTS}")
    for kernels in builds:
        for k in DRAFTS[1:]:
            found = speed(all_of(kernels, k), all_of(kernels, 0))
            print(f"{kernels}, speed, {k} drafts / none: {judged(found)}")
    return True


def runs_of(builds: Builds, rows: Rows) -> dict[str, list[Run]] | None:
    """The undisturbed runs, or nothing if there are too few or the counters are off."""
    runs = {
        name: [Run(**{k: v for k, v in x.items() if k != "valid"}) for x in found if x["valid"]]
        for name, found in rows.items()
    }
    checked = counted_over_expected([run for k in builds for run in runs[f"{k} {CONTROL}"]])
    dropped = sum(not x["valid"] for found in rows.values() for x in found)
    print(f"{dropped} runs dropped; our own load: counted/calculated {checked}")
    return runs if all(runs.values()) and within(checked) else None


def report_steps(builds: Builds, rows: Rows) -> bool:
    runs = runs_of(builds, rows)
    if runs is None:
        return False
    print(f"step      GPU ms and GB read: {', '.join(builds)}")
    usable = True
    for step in STEPS:
        ms = {k: [gpu_ms(runs[f"{k} {step} {text}"][-1]) for text in CASES] for k in builds}
        gb = {k: [read_gb(runs[f"{k} {step} {text}"][-1]) for text in CASES] for k in builds}
        print(f"{step:8s}" + "".join(f"  {middle(ms[k]):6.2f}" for k in builds), end="")
        print("".join(f"  {middle(gb[k]):6.3f}" for k in builds))
        for before, after in neighbors(builds):
            shorter = ratio([b / a for a, b in zip(ms[before], ms[after], strict=True)], [1.0])
            bytes_ = ratio([b / a for a, b in zip(gb[before], gb[after], strict=True)], [1.0])
            print(f"  {after} / {before}: GPU time {shorter}, bytes {bytes_}")
            like = builds[after].reads_like
            usable = usable and (within(bytes_) or (like is not None and before not in like))
    return usable


def report_experts(builds: Builds, rows: Rows) -> bool:
    runs = runs_of(builds, rows)
    if runs is None:
        return False
    print(f"tokens  weights    GPU ms and GB/s: {', '.join(builds)}")
    for n in TOKENS:
        ms = {(k, w): [gpu_ms(x) for x in runs[f"{k} {w} {n} 0"]] for k in builds for w in KINDS}
        gb = {(k, w): [read_gb(x) for x in runs[f"{k} {w} {n} 0"]] for k in builds for w in KINDS}
        for kind in KINDS:
            print(f"{n:6d}  {kind:9s}", end="")
            print("".join(f"  {middle(ms[k, kind]):6.2f}" for k in builds), end="")
            rates = [middle(gb[k, kind]) / middle(ms[k, kind]) * 1e3 for k in builds]
            print("".join(f"  {rate:5.0f}" for rate in rates))
            for before, after in neighbors(builds):
                print(f"  {after} / {before}: {ratio(ms[after, kind], ms[before, kind])}")
        for kernels in builds:
            base = ms[kernels, AS_IN_FILE]
            for order in (*ORDERS, CACHED):
                found = ratio(ms[kernels, order], base)
                print(f"{kernels}, {n} tokens, {order} / as in the file: {found}", end=" ")
                print(judge_order(found))
    print(f"(differences up to {SAME:.0%} do not matter)")
    return True


COLLECT: dict[str, Callable[[Builds, str], Rows]] = {
    "check": collect_check,
    "answers": collect_answers,
    "steps": collect_steps,
    "experts": collect_experts,
}
REPORT: dict[str, Callable[[Builds, Rows], bool]] = {
    "check": report_check,
    "answers": report_answers,
    "steps": report_steps,
    "experts": report_experts,
}


def report(builds: Builds, name: str, saved: Mapping[str, Any]) -> bool:
    usable = True
    for part, found in saved.items():
        print(f"\n== {name}: {part}; {found['environment']['power']}")
        if not REPORT[part](builds, found["runs"]):
            print("INVALID, or a criterion for the comparison was missed")
            usable = False
    return usable


def compare(builds: Builds, out: Path, known: Sequence[str]) -> int:
    """Arguments of the program: names of models and of measurements."""
    saved = json.loads(out.read_text()) if out.exists() else {}
    setups, parts = picked(SETUPS, known)
    for part in parts:
        for setup in setups if part != "check" else ["both models"]:
            environment = describe()
            runs = COLLECT[part](builds, setup)
            saved.setdefault(setup, {})[part] = {"environment": environment, "runs": runs}
            out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    return 0 if all([report(builds, name, each) for name, each in saved.items()]) else 1


if __name__ == "__main__":
    sys.exit(compare(BUILDS, ROOT / "results" / "kernels.json", list(COLLECT)))
