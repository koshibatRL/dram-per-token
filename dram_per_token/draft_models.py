"""Does a draft model in fewer bits make drafting faster?

A draft model reads all of its weights for every check. Fewer bits make that shorter, but its drafts
may be accepted less often. Compares the published file with smaller ones made from it, on the
fastest kernels we have. The speed without drafts has to be the one that kernels_few.py found. The
criteria were fixed before the final run; see docs/specs.
"""

import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.kernels import Rows
from dram_per_token.kernels_few import FEW, OUT, STEADY, ms_per_token
from dram_per_token.moe import AT_ONCE, DRAFTS, PROMPTS, SERVER, SETUPS, by_kind, command, picked
from dram_per_token.moe_time import SPEEDS, Answer, middle, quiet_answers, verdict

NONE = "none"
PUBLISHED = "as published"  # LFM2.5 in 8 bits, MiniCPM5 in 16
FOLDER = ROOT / "build" / "drafts"
FILES: dict[str, dict[str, Path]] = {
    "LFM2.5-8B-A1B": {"4 bits": FOLDER / "LFM2.5-8B-A1B-DSpark-Q4_K_S.gguf"},
    "MiniCPM5-15B-A2.5B": {
        "8 bits": FOLDER / "MiniCPM5-15B-A2.5B-DSpark-Q8_0.gguf",
        "4 bits": FOLDER / "MiniCPM5-15B-A2.5B-DSpark-Q4_K_S.gguf",
    },
}


SEEN = 16  # prompts of a trial with MiniCPM5 before the criteria were fixed


def files_of(setup: str) -> dict[str, Path]:
    return {PUBLISHED: SETUPS[setup].small} | FILES[setup]


def name_of(file: str, drafts: int, prompt: int) -> str:
    return f"{file}/{drafts} {prompt}"


def order(rng: random.Random) -> list[int]:
    return rng.sample(range(PROMPTS), PROMPTS)


def collect(setup: str) -> Rows:
    rng = random.Random(0)
    prompts = order(rng)
    blocks = [prompts[at : at + AT_ONCE] for at in range(0, PROMPTS, AT_ONCE)]
    files = files_of(setup)
    kinds = [(NONE, 0), *((file, k) for file in files for k in DRAFTS[1:])]
    sessions = [(file, k, block) for file, k in kinds for block in blocks]
    rng.shuffle(sessions)
    server = str(FEW.libraries / SERVER.name)
    found: Rows = {}
    for file, drafts, block in sessions:
        model = replace(SETUPS[setup], small=files.get(file, SETUPS[setup].small))
        load = [server if part == str(SERVER) else part for part in command(model, drafts)]
        for prompt, answer in quiet_answers(load, block):
            found.setdefault(name_of(file, drafts, prompt), []).append(asdict(answer))
    return found


def report(setup: str, rows: Rows) -> bool:
    def all_of(file: str, drafts: int) -> list[Answer]:
        names = [name_of(file, drafts, prompt) for prompt in range(PROMPTS)]
        return [next(Answer(**x) for x in rows[name] if x["valid"]) for name in names]

    def speed(new: list[Answer], old: list[Answer]) -> str:
        pairs = zip(new, old, strict=True)
        found = by_kind([(b.ms / b.tokens) / (a.ms / a.tokens) for a, b in pairs])
        return f"{found} {verdict(found, (1, 1), SPEEDS)}"

    none = all_of(NONE, 0)
    print(f"no drafts: {middle([x.ms / x.tokens for x in none]):.2f} ms/token")
    print("drafts  draft model   ms/token  ms/check  tokens/check  same text as without drafts")
    for k in DRAFTS[1:]:
        for file in files_of(setup):
            mine = all_of(file, k)
            print(f"{k:6d}  {file:12s}  {middle([x.ms / x.tokens for x in mine]):8.2f}", end="")
            print(f"  {middle([x.ms / x.checks for x in mine]):8.2f}", end="")
            print(f"  {sum(x.tokens for x in mine) / sum(x.checks for x in mine):12.2f}", end="")
            print(f"  {sum(a.text == b.text for a, b in zip(mine, none, strict=True))}")
    for k in DRAFTS[1:]:
        for file in files_of(setup):
            print(f"{k} drafts, {file} / none: {speed(all_of(file, k), none)}")
            if file != PUBLISHED:
                against = speed(all_of(file, k), all_of(PUBLISHED, k))
                print(f"{k} drafts, {file} / {PUBLISHED}: {against}")
    unseen = order(random.Random(0))[SEEN:]
    for file in files_of(setup):
        mine = all_of(file, 3)
        ratios = [none[p].ms / none[p].tokens / (mine[p].ms / mine[p].tokens) for p in unseen]
        print(f"3 drafts, {file} / none, the other {len(unseen)} prompts: {middle(ratios):.3f}")
    before = ms_per_token(json.loads(OUT.read_text())[setup]["answers"]["runs"], "few", 0)
    change = middle([x.ms / x.tokens for x in none]) / before - 1
    print(f"time without drafts against kernels_few.py: {change:+.1%}")
    if abs(change) > STEADY:
        print("INVALID: the computer was not as quiet as before")
    return abs(change) <= STEADY


def main() -> int:
    out = ROOT / "results" / "draft_models.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    for setup in picked(SETUPS)[0]:
        environment = describe()
        saved[setup] = {"environment": environment, "runs": collect(setup)}
        out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    usable = True
    for setup, found in saved.items():
        print(f"\n== {setup}; {found['environment']['power']}")
        usable = report(setup, found["runs"]) and usable
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
