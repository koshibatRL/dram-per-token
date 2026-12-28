"""Can the GPU do a step in fewer stages for any model, if the program finds them itself?

src/llama_stages_b13728.patch writes the merged operations into the files of two models, by hand.
src/llama_merge_b13728.patch deletes that and looks for them in the graph of any model instead,
right before the GPU gets it. This compares versions of the same program:
  kinds    reads random tokens with a small model of every kind that llama.cpp knows, on the CPU,
           and on the GPU without and with merged operations, and compares the scores; in several
           ways, because one text in a short context does not reach every part of the program
  again    the same with other random weights and corrected criteria, because a criterion of the
           first run was wrong
  shapes   times steps of models with the shape of well-known ones, and of the two real ones
  answers  writes answers to everyday texts, and records the power of the computer
  reads    writes a part of them again, and counts the bytes read from DRAM
  logits   compares the probabilities of the next token with those of llama.cpp
The criteria were fixed before the final run; see docs/specs.
"""

import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
from array import array
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dram_per_token.awake import BLOCKS, IN_BLOCK, SETTING, SPEEDS, Row, compared, judged, ms
from dram_per_token.chain import BUILDS as EARLIER
from dram_per_token.chain import (
    CHAIN,
    PLAIN,
    TABLES,
    by_version,
    bytes_read,
    collect_answers,
    collect_reads,
    is_steady,
    judge,
    prompts,
    same_tokens,
)
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state
from dram_per_token.kernels import Build, Rows, with_build
from dram_per_token.kernels_new import FOLDER
from dram_per_token.measure import Ratio, display_on, is_quiet, wait_until_quiet
from dram_per_token.moe import MAX_SESSIONS, SETUPS, picked
from dram_per_token.moe_time import middle
from dram_per_token.stages import (
    AT_ONCE,
    SAME,
    STAGES,
    THEIRS_AT_ONCE,
    collect_scores,
    rounding,
    surprise,
    texts,
)

PROGRAMS = FOLDER / "merged"
LIBRARIES = FOLDER / "llama.cpp-b13728-merge" / "build" / "bin"
MERGES = "GGML_METAL_STAGES=1"
GENERAL = Build(LIBRARIES, PROGRAMS, settings=(SETTING,))
MERGED = Build(LIBRARIES, PROGRAMS, settings=(SETTING, MERGES))
BY_HAND = Build(
    FOLDER / "llama.cpp-b13728-draw" / "build" / "bin",
    PROGRAMS,
    settings=(SETTING, "LLAMA_STAGES=1"),
)
ONE, HAND, ALL = "merged", "chains, by hand", "chains, merged"
BUILDS = {PLAIN: EARLIER[PLAIN], ONE: MERGED, HAND: BY_HAND, ALL: MERGED}
SCORES = {
    AT_ONCE: (GENERAL, "batch"),
    THEIRS_AT_ONCE: (EARLIER[PLAIN], "batch"),
    STAGES: (MERGED, "step"),
}

SMALL = PROGRAMS / "small"  # a folder for each format of the weights and seed
WEIGHTS = {"F32": 154, "Q4_K_M": 153}  # how many of the models work one token at a time
KINDS, AGAIN = "kinds", "again"
SEEDS = {KINDS: (1, 3), AGAIN: (101, 103)}  # the trials used only the first
SHAPES = PROGRAMS / "shapes"
FULL_SIZE = "full size"
# tokens at once, tokens one at a time, and how the memory is used
WAYS = {
    "short": ("9", "24", ""),
    "long": ("60", "80", ""),
    "moved": ("20", "24", "moved"),
    "shared": ("9", "48", "shared"),
    "split": ("9", "48", "split"),
}
# The squared error relative to the squares of the scores, between both versions on the GPU. Small
# models may have TIMES the error that the GPU has anyway in the short way, with weights in F32.
LEAST, TIMES = 1e-10, 10
# In the first run, one kind of model was too far, because llama.cpp rounds the queries of the
# attention, and this happened to matter little in the short way. So the second run also takes the
# error of reading all tokens one at a time, if it is larger. This way only sets the limits. And
# merging in F32 may not take the scores this many times farther from the CPU.
ALONE = "alone"
WORSE = 3
FAR = 1e-6  # for models of full size, which are not there in F32
SLOWEST = 0.98  # the speed relative to the version by hand that is still good enough
UNMERGED = "not merged"
SPEEDS_OF = {PLAIN: EARLIER[PLAIN], UNMERGED: GENERAL, ONE: MERGED}
TIMED = (32, 160)  # tokens at once, and then one at a time
LAYERS = 99  # all of them
OUT = ROOT / "results" / "merged.json"
COUNTS = re.compile(r"stages: (\d+), operations: (\d+) instead of (\d+)")


def options(setup: str, version: str, file: str) -> list[str]:
    """The program and its arguments."""
    chained = [str(CHAIN), str(TABLES / f"{setup}.gguf")] if version in (HAND, ALL) else ["1"]
    return ["chain_load", str(SETUPS[setup].large), file, *chained]


def distance(some: Sequence[float], others: Sequence[float]) -> float:
    if len(some) != len(others) or not some:
        return math.inf
    size = math.sumprod(others, others)
    apart = sum((a - b) ** 2 for a, b in zip(some, others, strict=True))
    found = apart / size if size else apart
    return found if math.isfinite(found) else math.inf


def scores_of(
    build: Build, model: Path, layers: int, way: str
) -> tuple[Sequence[float], list[int]]:
    """The scores after each step, and how many operations were merged and left in the last ones."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "scores"
        at_once, singles, memory = ("1", "139", "") if way == ALONE else WAYS[way]
        how = [str(model), str(layers), at_once, singles, str(out), *([memory] if memory else [])]
        load = with_build(build, "random_steps", *how)
        load[1:1] = ["GGML_METAL_STAGES_DEBUG=1"]
        # When many programs make kernels at once, Metal sometimes cannot read a file of its
        # own cache any more, and the program dies with this signal before it has started.
        for _ in range(3):
            run = subprocess.run(load, capture_output=True, text=True)
            if run.returncode != -signal.SIGBUS:
                break
            print(f"{model.name}, {way}: died while it made its kernels", file=sys.stderr)
        if run.returncode != 0:
            raise RuntimeError(f"{model.name}: {run.stderr[-300:]}")
        found = array("f")
        if out.exists():
            found.frombytes(out.read_bytes())
    counts = [list(map(int, each)) for each in COUNTS.findall(run.stderr)]
    return found, max(counts, default=[0, 0, 0])


def check_kind(model: Path, way: str) -> Row | None:
    """None for models that do not work one token at a time."""
    try:
        cpu, _ = scores_of(EARLIER[PLAIN], model, 0, way)
    except RuntimeError as error:
        return {"unusable": str(error)}  # llama.cpp itself cannot do it in this format
    if not cpu:
        return None
    row: Row = {}
    try:
        without, _ = scores_of(GENERAL, model, LAYERS, way)
        merged, counts = scores_of(MERGED, model, LAYERS, way)
        row["stages"], row["left"], row["operations"] = counts
    except RuntimeError as error:
        return {"error": str(error)}
    pairs = {"without": (without, cpu), "with": (merged, cpu), "apart": (merged, without)}
    return row | {name: float(f"{distance(*pair):.3g}") for name, pair in pairs.items()}


def collect_kinds(folder: Path, way: str, at_once: int) -> dict[str, Row | None]:
    models = sorted(folder.glob("*.gguf"))
    with ThreadPoolExecutor(at_once) as pool:
        found = pool.map(check_kind, models, [way] * len(models))
        return dict(zip((m.stem for m in models), found, strict=True))


def collect_all_kinds(part: str) -> dict[str, dict[str, Row | None]]:
    found = {}
    seeds = SEEDS[part]
    for seed in seeds if part == AGAIN else ():
        folder = SMALL / f"F32-{seed}"
        found[f"F32, seed {seed}, {ALONE}"] = collect_kinds(folder, ALONE, os.cpu_count() or 1)
    for way in WAYS:
        for seed in seeds:
            for name in WEIGHTS:
                folder = SMALL / f"{name}-{seed}"
                found[f"{name}, seed {seed}, {way}"] = collect_kinds(
                    folder, way, os.cpu_count() or 1
                )
        found[f"{FULL_SIZE}, {way}"] = collect_kinds(SHAPES, way, 1)
    return found


def limits(
    name: str, kinds: Mapping[str, Mapping[str, Row | None]], part: str = KINDS
) -> dict[str, float]:
    """How far apart the scores of each model may be."""
    if name.startswith(FULL_SIZE):
        return dict.fromkeys(kinds[name], FAR)
    _, seed, _ = name.split(", ")
    usual = [kinds[f"F32, {seed}, {way}"] for way in ("short", *([ALONE] if part == AGAIN else []))]
    errors = {
        m: max((each.get(m) or {}).get("without", math.inf) for each in usual) for m in usual[0]
    }
    # without a finite error, no distance is small enough
    return {m: max(LEAST, TIMES * e) for m, e in errors.items() if math.isfinite(e)}


def expected(name: str) -> int:
    return 4 if name.startswith(FULL_SIZE) else WEIGHTS[name.split(", ")[0]]


def is_far(row: Row, limit: float) -> bool:
    return "error" in row or bool(row["apart"] > limit)


def is_worse(row: Row) -> bool:
    """Whether merging took the scores away from those of the CPU. Means something only in F32."""
    return "error" in row or bool(row["with"] > max(LEAST, WORSE * row["without"]))


def report_kinds(
    rows: Mapping[str, Row | None],
    limit: Mapping[str, float],
    count: int,
    against_cpu: bool = False,
) -> bool:
    ran = {name: row for name, row in rows.items() if row is not None and "unusable" not in row}
    unusable = [name for name, row in rows.items() if row is not None and "unusable" in row]
    far = [name for name, row in ran.items() if is_far(row, limit.get(name, 0.0))]
    merged = [row for row in ran.values() if row.get("stages")]
    print(f"{len(rows)} models, {len(ran)} of them one token at a time, ", end="")
    print(f"{len(merged)} with merged operations, {len(far)} TOO FAR", *far)
    worse = [name for name, row in ran.items() if against_cpu and is_worse(row)]
    if against_cpu:
        nearer = sum(row["with"] < row["without"] for row in merged)
        print(f"nearer to the CPU with merged operations: {nearer}; {len(worse)} WORSE", *worse)
    if unusable:
        print("llama.cpp itself does not run:", *unusable)
    if merged:
        left, before = (sum(row[key] for row in merged) for key in ("left", "operations"))
        share = middle([row["left"] / row["operations"] for row in merged])
        print(f"operations left: {left} of {before}; {share:.2f} for the model in the middle")
        worst = max(merged, key=lambda row: row["apart"])
        names = [name for name, row in ran.items() if row is worst]
        print(f"largest distance between both: {worst['apart']:.1e}, {names[0]}")
    if len(ran) != count:
        print(f"INCOMPLETE: {count} models should work one token at a time")
    return len(ran) == count and not far and not worse


def shapes() -> dict[str, Path]:
    return {path.stem: path for path in sorted(SHAPES.glob("*.gguf"))} | {
        setup: model.large for setup, model in SETUPS.items()
    }


def collect_times(model: Path, rows: list[Row], save: Callable[[], None]) -> None:
    rng = random.Random(0)
    for block in range(BLOCKS):
        for name in rng.sample(list(SPEEDS_OF), len(SPEEDS_OF)):
            how = [str(model), str(LAYERS), *map(str, TIMED), "-"]
            load = with_build(SPEEDS_OF[name], "random_steps", *how)
            for _ in range(MAX_SESSIONS):
                check_state()
                wait_until_quiet()
                out = subprocess.run(load, check=True, capture_output=True, text=True).stdout
                about = {"version": name, "block": block, "valid": is_quiet()}
                rows.append(json.loads(out) | about)
                save()
                if about["valid"]:
                    break
            else:
                raise RuntimeError("other programs kept the computer busy")


def report_times(rows: Sequence[Row]) -> bool:
    found = {
        name: sorted(
            (r for r in rows if r["valid"] and r["version"] == name), key=lambda r: int(r["block"])
        )
        for name in SPEEDS_OF
    }
    if any([row["block"] for row in each] != list(range(BLOCKS)) for each in found.values()):
        print("INCOMPLETE: the run stopped midway, so there is no result")
        return False
    print(", ".join(f"{name} {middle(list(map(ms, r))):.2f} ms" for name, r in found.items()))
    for new, old in ((ONE, UNMERGED), (ONE, PLAIN), (UNMERGED, PLAIN)):
        print(f"  {new} / {old}: {judged(compared(ms, found[old], found[new]), SPEEDS)}")
    return is_steady(PLAIN, found[PLAIN])


def fast_enough(speed: Ratio) -> str:
    """May the version that finds the operations itself replace the one written by hand?"""
    if speed.low >= SLOWEST:
        return "FAST ENOUGH to replace it"
    return "TOO SLOW to replace it" if speed.high < SLOWEST else "UNDECIDED, so it stays"


def report_answers(rows: Sequence[Row]) -> bool:
    found = by_version(BUILDS, rows)
    if found is None:
        return False
    for new, old in ((ALL, HAND), (ALL, PLAIN), (ONE, PLAIN)):
        judge(f"{new} / {old}", found[new], found[old])
    print(f"{ALL}, against {HAND}: {fast_enough(compared(ms, found[HAND], found[ALL]))}")
    for new, old in ((ALL, ONE), (ALL, HAND), (ALL, PLAIN)):
        same = same_tokens(found[new], found[old])
        print(f"{new}: the same tokens as {old} for {same} of {BLOCKS * IN_BLOCK} texts", end="")
        print("" if old != ONE else " SAME" if same == BLOCKS * IN_BLOCK else " A MISTAKE")
    return is_steady(PLAIN, found[PLAIN])


def report_reads(rows: Rows) -> bool:
    mb = bytes_read(BUILDS, rows)
    if mb is None:
        return False
    for name, each in mb.items():
        ratio = middle([a / b for a, b in zip(each, mb[HAND], strict=True)])
        print(f"{name:16s}  {middle(each):7.1f} MB per token, {ratio:.3f} x {HAND}", end="")
        print("" if name != ALL else " SAME" if SAME[0] <= ratio <= SAME[1] else " DIFFERENT")
    return True


def report_scores(rows: Mapping[str, list[Row]]) -> None:
    kl = {name: [value for row in rows[name] for value in row["kl"]] for name in SCORES}
    plain = surprise(rows[PLAIN])
    for name, each in kl.items():
        off = surprise(rows[name]) - plain
        judged_as = "" if name == AT_ONCE else f" {rounding(each, kl[AT_ONCE], off)}"
        print(f"{ONE if name == STAGES else name}: distance {sum(each) / len(each):.1e}", end="")
        print(f" (median {middle(each):.1e}), surprise {off:+.5f}{judged_as}")


def measure(setup: str, parts: Iterable[str], mine: Row, save: Callable[[], None]) -> None:
    with prompts(setup, texts()) as file:
        if "answers" in parts:
            rows: list[Row] = []
            mine["answers"] = {"environment": check_state(), "rows": rows}
            collect_answers(setup, file, BUILDS, options, rows, save)
        if "reads" in parts:
            state = check_state()
            runs = collect_reads(setup, file, BUILDS, options)
            mine["reads"] = {"environment": state, "runs": runs}
        if "logits" in parts:
            state = check_state()
            scores = collect_scores(setup, file, mine["answers"]["rows"], SCORES)
            mine["logits"] = {"environment": state, "scores": scores}
        save()


def main() -> int:
    parts, setups = picked((KINDS, AGAIN, "shapes", "answers", "reads", "logits"), SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    with display_on():
        for part in SEEDS:
            if part in parts:
                saved[part] = collect_all_kinds(part)
                save()
        if "shapes" in parts:
            saved["shapes"] = {"environment": check_state(), "rows": {}}
            for name, model in shapes().items():
                collect_times(model, saved["shapes"]["rows"].setdefault(name, []), save)
        for setup in setups:
            measure(setup, parts, saved.setdefault(setup, {}), save)
    usable = True
    for part in SEEDS:
        kinds = saved.get(part, {})
        for name, rows in kinds.items():
            if name.endswith(ALONE):
                continue  # only for the limits
            print(f"\n== a model of every kind, {name}")
            exact = part == AGAIN and name.startswith("F32")
            good = report_kinds(rows, limits(name, kinds, part), expected(name), exact)
            # if there is a second run, it decides
            usable = usable and (good or (part == KINDS and AGAIN in saved))
    for name, times in saved.get("shapes", {"rows": {}})["rows"].items():
        print(f"\n== {name}: one token at a time")
        usable = report_times(times) and usable
    for setup in SETUPS:
        found = saved.get(setup, {})
        if "answers" in found:
            print(f"\n== {setup}: answers")
            usable = report_answers(found["answers"]["rows"]) and usable
        if "reads" in found:
            print(f"\n== {setup}: reads")
            usable = report_reads(found["reads"]["runs"]) and usable
        if "logits" in found:
            print(f"\n== {setup}: logits")
            report_scores(found["logits"]["scores"])
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
