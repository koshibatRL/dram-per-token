"""Can another format of the experts make a mixture-of-experts model faster?

Runs only the products with the experts, first with the same bytes in other places, then with the
weights in other encodings, and finally with nearly all bytes from the cache of the chip, which no
order can beat. The criteria were fixed before the final run; see docs/specs.
"""

import json
import sys
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import CONTROL, Ratio, Run, counted_over_expected, ratio, within
from dram_per_token.moe import SETUPS
from dram_per_token.moe_time import collect_rounds, gpu_ms, middle, read_gb, verdict

LAYERS = 4  # loaded in every format; a step goes through them four times
TOKENS = (1, 4)
AS_IN_FILE = "different"
ORDERS = ("near", "packed")
ENCODINGS = ("q4_K", "q4_0", "q6_K", "q8_0")
CACHED = "cached"
ROUNDS = 8
SAME = 0.03  # changes up to this do not matter
MAX_CACHED_BYTES = 0.2  # of those of the ordinary experts, or the bound says nothing


def collect(setup: str) -> dict[str, list[Run]]:
    load = [str(ROOT / "build" / "experts"), str(SETUPS[setup].large), str(LAYERS)]
    kinds = (AS_IN_FILE, *ORDERS, *ENCODINGS, CACHED)
    return collect_rounds(load, [[f"{kind} {n} 0" for n in TOKENS for kind in kinds]] * ROUNDS)


def judge_order(found: Ratio) -> str:
    if found.low >= 1 - SAME and found.high <= 1 + SAME:
        return "MAKES NO DIFFERENCE"
    return verdict(found, (1 - SAME, 1 + SAME), ("FASTER", "UNDECIDED", "SLOWER"))


def report(setup: str, saved: Mapping[str, Any]) -> bool:
    everything = {
        name: [Run(**{k: v for k, v in run.items() if k != "valid"}) for run in each]
        for name, each in saved["runs"].items()
    }
    runs = {name: [run for run in each if run.valid] for name, each in everything.items()}
    checked = counted_over_expected(runs[CONTROL])
    dropped = sum(not run.valid for each in everything.values() for run in each)
    print(f"\n== {setup}; {saved['environment']['power']}, {dropped} runs dropped; ", end="")
    print(f"our own load: counted/calculated {checked}")
    if not all(runs.values()) or not within(checked):
        print("INVALID: too few quiet runs, or the counted bytes are off")
        return False

    def times(kind: str, n: int) -> list[float]:
        return [gpu_ms(run) for run in runs[f"{kind} {n} 0"]]

    def read(kind: str, n: int) -> float:
        return middle([read_gb(run) for run in runs[f"{kind} {n} 0"]])

    print("tokens  format     GPU ms  GB read  GB/s")
    for n in TOKENS:
        for kind in (AS_IN_FILE, *ORDERS, CACHED, *ENCODINGS):
            ms, gb = middle(times(kind, n)), read(kind, n)
            print(f"{n:6d}  {kind:9s}  {ms:6.2f}  {gb:7.3f}  {gb / ms * 1e3:4.0f}")
    usable = True
    for n in TOKENS:
        base = times(AS_IN_FILE, n)
        for order in ORDERS:
            found = ratio(times(order, n), base)
            print(f"{n} tokens, {order} / as in the file: {found} {judge_order(found)}")
        bound = ratio(times(CACHED, n), base)
        usable = usable and read(CACHED, n) < MAX_CACHED_BYTES * read(AS_IN_FILE, n)
        print(f"{n} tokens, from the cache / as in the file: {bound}", end=" ")
        print(verdict(bound, (0.9, 0.9), ("DRAM COSTS TIME", "UNDECIDED", "NO ORDER CAN SAVE 10%")))
        coding = ratio(times("q4_0", n), times("q4_K", n))
        print(f"{n} tokens, q4_0 / q4_K, which have the same size: {coding}", end=" ")
        print(verdict(coding, (0.9, 0.9), ("THE ENCODING MATTERS", "UNDECIDED", "IT HARDLY DOES")))
    print("" if usable else "INVALID: the cached experts still come from DRAM")
    return usable


def main() -> int:
    out = ROOT / "results" / "expert_format.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    setups = [name for name in SETUPS if name in sys.argv[1:]] or list(SETUPS)
    for setup in setups:
        environment = describe()
        runs = collect(setup)
        rows = {n: [asdict(r) | {"valid": r.valid} for r in rs] for n, rs in runs.items()}
        saved[setup] = {"environment": environment, "runs": rows}
        out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    return 0 if all([report(setup, saved[setup]) for setup in setups]) else 1


if __name__ == "__main__":
    sys.exit(main())
