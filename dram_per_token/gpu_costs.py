"""What do instructions and loads cost on the GPU, in clocks?

Apple does not publish these numbers, but they decide how a kernel has to look so that it waits for
DRAM and not for itself. Every cost is the difference between two runs that differ only in the
number of instructions or loads. Other programs on the GPU disturb this, so everything is measured
in several rounds; look at the range, not only at the median.
"""

import json
import statistics
import subprocess
import sys
from collections.abc import Iterable
from itertools import batched
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe

PROGRAM = ROOT / "build" / "gpu_costs"
KERNELS = ROOT / "src" / "gpu_costs.metal"
CORES = 16  # of the GPU of this M2 Pro
WIDTH = 32  # threads of a simdgroup
FEWER, MORE = 8, 16  # steps per round of a loop

STEPS = {  # type and what is done to a; b and c do not change
    "fma, 32 bits": ("float", "a=fma(a,b,c)"),
    "fma, 16 bits": ("half", "a=fma(a,b,c)"),
    "fma with a 16-bit factor": ("float", "a=fma(b,float(as_type<half2>(a).x),a)"),
    "and + add, integers": ("uint", "a=(a&b)+c"),
    "shift + and + add": ("uint", "a=((a>>4)&b)+c"),
    "multiply + add, integers": ("uint", "a=a*b+c"),
    "integer to float": ("float", "a=float(as_type<uint>(a))"),
    "exchange in a simdgroup + add": ("float", "a=simd_shuffle_xor(a,ushort(1))+b"),
    "sum over a simdgroup": ("float", "a=simd_sum(a)"),
    "sum over 4 threads": ("float", "a=quad_sum(a)"),
}
LOADS = {  # type, threads that share an element, elements to the next one
    "512 bytes in a row": ("uint4", 1, 1),
    "16 bytes every 64": ("uint4", 1, 4),
    "16 bytes every 128": ("uint4", 1, 8),
    "8 threads each from 4 blocks of Q4_K": ("uint4", 8, 9),
    "the same 16 bytes": ("uint4", 32, 1),
    "128 bytes in a row": ("uint", 1, 1),
}
KB, MB = 1 << 10, 1 << 20
LOAD_RANGES = (4 * KB, 1 * MB)
ROUNDS = 5
RANGES = (4 * KB, 64 * KB, 1 * MB, 4 * MB, 12 * MB, 16 * MB, 24 * MB, 64 * MB, 256 * MB)
JUMP = 65 * 16  # elements: 65 pieces of 64 bytes, which visits all pieces of a power of two


def run(lines: Iterable[str]) -> list[tuple[float, float]]:
    """Seconds and clocks of every kernel."""
    out = subprocess.run(
        ["/usr/bin/env", f"GPU_CORES={CORES}", str(PROGRAM), str(KERNELS)],
        input="".join(f"{line}\n" for line in lines),
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    rows = [json.loads(line) for line in out.splitlines()]
    return [(row["us"] * 1e-6, row["us"] * 1e3 * sum(row["ghz"]) / 2) for row in rows]


def of_steps(repeats: int = 5) -> dict[str, float]:
    """Clocks that a core needs for one step of a simdgroup."""
    groups, threads, loops = 256, 256, 1200
    found = run(
        f"steps {groups} {threads} {repeats} 16 LOOPS={loops} PER={per} TYPE={kind} STEP={step}"
        for kind, step in STEPS.values()
        for per in (FEWER, MORE)
    )
    added = groups * threads / WIDTH * loops * 4 * (MORE - FEWER)
    clocks = [(more[1] - fewer[1]) * CORES / added for fewer, more in batched(found, 2)]
    return dict(zip(STEPS, clocks, strict=True))


def of_loads(repeats: int = 5) -> dict[str, list[float]]:
    """Clocks that a core needs for one load of a simdgroup, by the range in which they are."""
    groups, threads, loops = 64, 256, 800
    found = run(
        f"loads {groups} {threads} {repeats} {span} LOOPS={loops} PER={per} UNIT={kind}"
        f" SHARE={share} GAP={gap}"
        for kind, share, gap in LOADS.values()
        for span in LOAD_RANGES
        for per in (FEWER, MORE)
    )
    added = groups * threads / WIDTH * loops * (MORE - FEWER)
    clocks = [(more[1] - fewer[1]) * CORES / added for fewer, more in batched(found, 2)]
    return dict(zip(LOADS, map(list, batched(clocks, len(LOAD_RANGES))), strict=True))


def of_ranges(repeats: int = 3) -> dict[int, tuple[float, float]]:
    """GB/s of reading a range again and again, and the clocks until a value can be used."""
    groups, threads, waits = 64, 256, 1000
    simdgroups = groups * threads // WIDTH
    loops = {span: max(400, 3 * span // (WIDTH * 16) // simdgroups // 16 + 1) for span in RANGES}
    speeds = run(f"around {groups} {threads} {repeats} {n} LOOPS={loops[n]}" for n in RANGES)
    chases = [f"chase 1 32 {repeats} {n} LOOPS={waits} JUMP={JUMP % (n // 4)}u" for n in RANGES]
    (_, base), *delays = run([f"chase 1 32 {repeats} {RANGES[0]} LOOPS={waits} NO_LOAD=1", *chases])
    return {
        n: (groups * threads * loops[n] * 16 * 16 / speed[0] / 1e9, (delay[1] - base) / waits / 16)
        for n, speed, delay in zip(RANGES, speeds, delays, strict=True)
    }


def size(span: int) -> str:
    return f"{span // MB} MB" if span >= MB else f"{span // KB} KB"


def spread(values: Iterable[float], digits: int) -> str:
    found = sorted(values)
    low, mid, high = found[0], statistics.median(found), found[-1]
    return f"{mid:.{digits}f} ({low:.{digits}f}-{high:.{digits}f})"


def main() -> int:
    environment = describe()
    rounds: list[dict[str, Any]] = [
        {"steps": of_steps(), "loads": of_loads(), "ranges": of_ranges()} for _ in range(ROUNDS)
    ]
    out = ROOT / "results" / "gpu_costs.json"
    saved = {"environment": environment, "rounds": rounds}
    out.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    print(f"M2 Pro, {CORES} GPU cores; {environment['power']}. Median and range of {ROUNDS} rounds")
    print("clocks of a core for one step of 32 threads")
    for name in STEPS:
        print(f"  {name:38s} {spread((x['steps'][name] for x in rounds), 2)}")
    places = ", ".join(map(size, LOAD_RANGES))
    print(f"clocks of a core for one load of 32 threads, within {places}")
    for name in LOADS:
        found = [spread((x["loads"][name][i] for x in rounds), 1) for i in range(len(LOAD_RANGES))]
        print(f"  {name:38s} {', '.join(found)}")
    print("range   GB/s, clocks until a value can be used")
    for span in RANGES:
        speed, delay = (spread((x["ranges"][span][i] for x in rounds), 0) for i in (0, 1))
        print(f"{size(span):>6s}  {speed}, {delay}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
