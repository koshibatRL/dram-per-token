"""Does the GPU write faster if it does a step in fewer stages?

A step is a few hundred small operations, most of which need the result of the one before. After
each, the GPU waits for its last thread, and values go to memory and back.
src/llama_stages_b13728.patch puts the small operations into the products with the matrices next
to them. This compares the same program in four versions:
  answers  writes answers to everyday texts, and records the power of the computer
  reads    writes a part of them again, and counts the bytes read from DRAM
  logits   reads the texts and the beginning of the answers, one token at a time, and compares the
           probabilities of the next token with those of llama.cpp, because the order of the
           additions changed
The criteria were fixed before the final run; see docs/specs.
"""

import json
import random
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean, median
from typing import Any

from dram_per_token.awake import BLOCKS, IN_BLOCK, SETTING, Row, compared, long_texts, ms
from dram_per_token.chain import BUILDS as EARLIER
from dram_per_token.chain import (
    CHAIN,
    PLAIN,
    SEEN,
    TABLE,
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
from dram_per_token.chain import texts as earlier_texts
from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state
from dram_per_token.kernels import Build, Rows, with_build
from dram_per_token.kernels_new import FOLDER
from dram_per_token.measure import display_on
from dram_per_token.moe import SETUPS, picked
from dram_per_token.moe_time import middle

PROGRAMS = FOLDER / "stages"
STAGED = Build(
    FOLDER / "llama.cpp-b13728-stages" / "build" / "bin",
    PROGRAMS,
    settings=(SETTING, "LLAMA_STAGES=1"),
)
STAGES, ALL = "stages", "chains, table, stages"
BUILDS = {PLAIN: EARLIER[PLAIN], STAGES: STAGED, TABLE: EARLIER[TABLE], ALL: STAGED}
SCORED = 448  # tokens of each answer
OURS = Build(EARLIER[TABLE].libraries, PROGRAMS)
AT_ONCE = "ours, whole texts at once"  # the yardstick: the same weights, but other kernels
THEIRS_AT_ONCE = (
    f"{PLAIN}, whole texts at once"  # with a division in half precision that ours avoid
)
SCORES = {
    AT_ONCE: (OURS, "batch"),
    THEIRS_AT_ONCE: (EARLIER[PLAIN], "batch"),
    "ours, one token at a time": (OURS, "step"),
    STAGES: (STAGED, "step"),
}
OFF = 0.005  # nats per token
SAME = (0.98, 1.02)
OUT = ROOT / "results" / "stages.json"


def texts() -> list[int]:
    """Long texts that neither the table, nor a trial, nor the run of chain.py has seen."""
    seen = {*SEEN, *earlier_texts()}
    left = [text for text in long_texts() if text % 2 == 0 and text not in seen]
    return random.Random(0).sample(left, BLOCKS * IN_BLOCK)


def options(setup: str, version: str, file: str) -> list[str]:
    """The program and its arguments."""
    chained = [str(CHAIN), str(TABLES / f"{setup}.gguf")] if version in (TABLE, ALL) else ["1"]
    return ["chain_load", str(SETUPS[setup].large), file, *chained]


def beginnings(rows: Sequence[Row]) -> list[list[int]]:
    """The first tokens that the published version wrote after each text."""
    mine = {row["block"]: row["tokens"] for row in rows if row["valid"] and row["version"] == PLAIN}
    if sorted(mine) != list(range(BLOCKS)):
        raise RuntimeError("the answers come first")
    return [tokens[:SCORED] for block in range(BLOCKS) for tokens in mine[block]]


def score(setup: str, build: Build, texts: Path, how: str, task: str, logits: Path) -> list[Row]:
    load = with_build(build, "logits", str(SETUPS[setup].large), str(texts), how, task, str(logits))
    out = subprocess.run(load, check=True, capture_output=True, text=True).stdout
    return [json.loads(line) for line in out.splitlines()]


def collect_scores(
    setup: str,
    file: str,
    rows: Sequence[Row],
    versions: Mapping[str, tuple[Build, str]] = SCORES,
) -> dict[str, list[Row]]:
    """What src/logits.cpp prints for the tokens of the answers, but not for the prompts."""
    with tempfile.TemporaryDirectory() as folder:
        texts, logits = Path(folder) / "texts.txt", Path(folder) / "logits"
        asked = Path(file).read_text().splitlines()
        lines = [
            " ".join([text, *map(str, made)])
            for text, made in zip(asked, beginnings(rows), strict=True)
        ]
        texts.write_text("\n".join(lines) + "\n")
        found = {PLAIN: score(setup, BUILDS[PLAIN], texts, "step", "write", logits)}
        for name, (build, how) in versions.items():
            found[name] = score(setup, build, texts, how, "compare", logits)
    # the last token of a prompt predicts the first of the answer, and nothing follows the last
    starts = [len(text.split()) - 1 for text in asked]
    return {
        name: [
            {"surprise": round(sum(row["surprise"][start:-1]), 4)}
            | {key: row[key][start:-1] for key in ("kl", "other") if key in row}
            | {"tokens": len(row["surprise"]) - 1 - start}
            for row, start in zip(each, starts, strict=True)
        ]
        for name, each in found.items()
    }


def surprise(rows: Sequence[Row]) -> float:
    """Nats per token."""
    return float(sum(row["surprise"] for row in rows) / sum(row["tokens"] for row in rows))


def rounding(distances: Sequence[float], usual: Sequence[float], off: float) -> str:
    """Is a version as close to llama.cpp as the same weights in other kernels?"""
    if abs(off) >= OFF or median(distances) > median(usual):
        return "MORE THAN ROUNDING"
    return "ROUNDING" if fmean(distances) <= fmean(usual) else "UNDECIDED"


def report_answers(rows: Sequence[Row]) -> bool:
    found = by_version(BUILDS, rows)
    if found is None:
        return False
    for new, old in ((ALL, TABLE), (ALL, PLAIN), (STAGES, PLAIN)):
        judge(f"{new} / {old}", found[new], found[old])
    for new, old in ((ALL, STAGES), (ALL, TABLE), (ALL, PLAIN)):
        same = same_tokens(found[new], found[old])
        print(f"{new}: the same tokens as {old} for {same} of {BLOCKS * IN_BLOCK} texts", end="")
        print("" if old != STAGES else " SAME" if same == BLOCKS * IN_BLOCK else " A MISTAKE")
    print(f"not judged: speed, {TABLE} / {PLAIN}: {compared(ms, found[PLAIN], found[TABLE])}")
    return is_steady(PLAIN, found[PLAIN])


def report_reads(rows: Rows) -> bool:
    mb = bytes_read(BUILDS, rows)
    if mb is None:
        return False
    for name, each in mb.items():
        print(f"{name:21s}  {middle(each):7.1f} MB per token", end="")
        ratio = middle([a / b for a, b in zip(each, mb[TABLE], strict=True)])
        print(f", {ratio:.3f} x {TABLE}", end="")
        print("" if name != ALL else " SAME" if SAME[0] <= ratio <= SAME[1] else " DIFFERENT")
    return True


def report_scores(rows: dict[str, list[Row]]) -> None:
    kl = {name: [value for row in rows[name] for value in row["kl"]] for name in SCORES}
    plain = surprise(rows[PLAIN])
    print(f"{PLAIN}: surprise {plain:.5f} nats per token, {len(kl[STAGES])} tokens")
    for name, each in kl.items():
        off = surprise(rows[name]) - plain
        print(f"{name}: distance {fmean(each):.1e} (median {median(each):.1e}", end="")
        print(f", at most {max(each):.1e}), surprise {off:+.5f}, another first choice", end="")
        print(f" for {sum(sum(row['other']) for row in rows[name])}", end="")
        # the version of llama.cpp shows that the criterion can fail
        judged = name in (STAGES, THEIRS_AT_ONCE)
        print(f" {rounding(each, kl[AT_ONCE], off)}" if judged else "")


def main() -> int:
    parts, setups = picked(("answers", "reads", "logits"), SETUPS)
    saved: dict[str, Any] = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save() -> None:
        OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")

    with display_on():
        for setup in setups:
            mine = saved.setdefault(setup, {})
            for part in parts:
                if part in mine:
                    mine.setdefault("earlier", []).append(mine.pop(part))
            with prompts(setup, texts()) as file:
                if "answers" in parts:
                    rows: list[Row] = []
                    mine["answers"] = {"environment": check_state(), "rows": rows}
                    collect_answers(setup, file, BUILDS, options, rows, save)
                if "reads" in parts:
                    state = check_state()
                    runs = collect_reads(setup, file, BUILDS, options)
                    mine["reads"] = {"environment": state, "runs": runs}
                    save()
                if "logits" in parts:
                    state = check_state()
                    scores = collect_scores(setup, file, mine["answers"]["rows"])
                    mine["logits"] = {"environment": state, "scores": scores}
                    save()
    usable = True
    for setup, found in saved.items():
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
