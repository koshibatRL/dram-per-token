"""Which banks share a channel of DRAM?

A channel carries the data of its banks one after the other. So the banks of a channel, read all at
once, cannot be faster than the channel, however many there are. This finds the partners of a single
kilobyte of a page by their speed, derives those of all others from them, and compares banks that
should share a channel with as many that should not.
The criteria were fixed before the final run; see docs/specs.
"""

import array
import json
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.draft_texts import check_state
from dram_per_token.measure import display_on, is_quiet, load_program, wait_until_quiet
from dram_per_token.row_mates import (
    BLOCKS,
    FITTED,
    GROUPS,
    HELD_OUT,
    PAGES,
    WINDOW,
    Pair,
    Place,
    check,
    command,
    fit,
    parse,
    share,
    tell,
)
from dram_per_token.whole_rows import misplaced, settle

SEEDS = (81, 82, 83)
SPARE = (84, 85, 86)  # one for each run whose map of the banks does not hold
PLACED = 0.95  # of the pages have to be on the map
MUDDLED = 0.01  # of the pairs of pages may collide at several XORs, which only noise can do
PATIENCE = 2  # so many times as many rounds as needed, at most
BLOCK = 256  # bytes
IN_KB = 4  # blocks of a page that follow each other, and that share a channel if we are right
KBS = BLOCKS // IN_KB  # of a page, and channels of the computer
RUNS = 9
LOOKS = 2  # at each set of banks, and the faster one counts: other programs only slow it down
CHANNEL_GB_S = 12.8  # 16 bits at 6400 MT/s
FULL = 0.9  # of this, if the 16 banks of a channel fill it
MORE = 1.5  # how much faster 16 banks of four channels have to be than of one
TWICE = (1.8, 2.2)  # the median of two channels against one
APART = 1.5  # every two channels against one; it would be 1 if they were the same
TOLD = 0.9  # of the pairs of kilobytes
NEAR = 8  # XOR of channel numbers whose banks slowed each other a little in the trials
OUT = ROOT / "results" / "channels.json"
Banks = Sequence[int]


def calm(pairs: Sequence[Pair]) -> bool:
    return sum(len(xors) > 1 for _, _, xors in pairs) <= MUDDLED * len(pairs)


def look(process: Any, count: int) -> tuple[list[Pair], int]:
    """Pair all pages at random so many times, and how often this had to be repeated."""
    found: list[Pair] = []
    kept = 0
    for tries in range(1, PATIENCE * count + 1):
        pairs = parse(tell(process, "random"))
        if calm(pairs):
            found += pairs
            kept += 1
        if kept == count:
            return found, tries - count
    raise RuntimeError("too many rounds were disturbed")


class Reader:
    """Reads the blocks of some banks, as many of each, on the GPU."""

    def __init__(self, process: Any, place: Place, rng: random.Random, folder: str) -> None:
        self.process, self.rng, self.path = process, rng, Path(folder) / "order"
        found: list[list[list[int]]] = []
        for start in range(0, PAGES, WINDOW):
            banks: list[list[int]] = [[] for _ in range(GROUPS * BLOCKS)]
            for page in range(start, start + WINDOW):
                if page in place:
                    group, xor = place[page]
                    for block in range(BLOCKS):
                        banks[group * BLOCKS + (block ^ xor)].append(page * BLOCKS + block)
            least = min(map(len, banks))
            found.append([rng.sample(blocks, least) for blocks in banks])
        self.windows = found

    def gb_s(self, banks: Banks, windows: int = PAGES // WINDOW) -> float:
        order = array.array("I")
        for window in self.windows[:windows]:
            blocks = [block for bank in banks for block in window[bank]]
            self.rng.shuffle(blocks)
            order.extend(blocks)
        self.path.write_bytes(order.tobytes())
        tell(self.process, f"order 0 {self.path}")
        us = tell(self.process, f"cold 0 {RUNS}")["us"]
        return float(len(order) * BLOCK / median(us[1:]) / 1e3)


def kb(group: int, number: int) -> list[int]:
    """The banks of a kilobyte of a page, in the numbering of its group."""
    return [(group * KBS + number) * IN_KB + i for i in range(IN_KB)]


def channel(number: int, offsets: Sequence[int]) -> list[int]:
    """The banks that share a channel if the rule holds, a kilobyte of each group."""
    return [bank for g, offset in enumerate(offsets) for bank in kb(g, number ^ offset)]


def spread(numbers: Sequence[int], offsets: Sequence[int]) -> list[int]:
    """As many banks, also a kilobyte of each group, but each of another channel."""
    return [
        bank
        for g, (number, offset) in enumerate(zip(numbers, offsets, strict=True))
        for bank in kb(g, number ^ offset)
    ]


def where(place: Place, page: int, offsets: Sequence[int]) -> int:
    """The channel of the first kilobyte of a page."""
    group, xor = place[page]
    return xor // IN_KB ^ offsets[group]


def strides(place: Place, offsets: Sequence[int]) -> dict[str, list[int]]:
    """How the first kilobytes of the pages spread over the channels."""
    first = Counter(where(place, page, offsets) for page in place)
    runs: Counter[int] = Counter()
    for page in range(0, PAGES, KBS):
        if all(page + i in place for i in range(KBS)):
            runs[len({where(place, page + i, offsets) for i in range(KBS)})] += 1
    return {
        "pages_by_channel": [first[c] for c in range(KBS)],
        "channels_of_16_pages": [runs[n] for n in range(KBS + 1)],
    }


def run(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    with load_program(command(seed)) as process, tempfile.TemporaryDirectory() as folder:
        wait_until_quiet()
        fitted, repeated = look(process, FITTED)
        held_out, more = look(process, HELD_OUT)
        place = settle(fit(fitted, rng), fitted)
        quiet = [is_quiet()]
        reader = Reader(process, place, rng, folder)
        wait_until_quiet()
        partner_looks = [
            [[reader.gb_s(kb(0, 0) + kb(g, number)) for number in range(KBS)] for _ in range(LOOKS)]
            for g in range(1, GROUPS)
        ]
        partners = [[max(both) for both in zip(*each, strict=True)] for each in partner_looks]
        offsets = [0, *(each.index(min(each)) for each in partners)]

        numbers = range(1, KBS)  # not the one that the rule comes from
        two = list(combinations(range(KBS), 2))
        halves = [channel(c, offsets)[:8] + channel(c ^ NEAR, offsets)[8:] for c in numbers]
        apart = [rng.sample(numbers, GROUPS) for _ in numbers]
        arms = {
            "one bank": [[channel(c, offsets)[rng.randrange(16)]] for c in numbers],
            "4 of a channel": [channel(c, offsets)[:4] for c in numbers],
            "8 of a channel": [channel(c, offsets)[:8] for c in numbers],
            "16 of a channel": [channel(c, offsets) for c in numbers],
            "8 of two channels": [spread(some, offsets)[:8] for some in apart],
            "16 of four channels": [spread(some, offsets) for some in apart],
            f"16 of channels c and c^{NEAR}": halves,
            "32 of two channels": [channel(a, offsets) + channel(b, offsets) for a, b in two],
        }
        looks: dict[str, list[list[float]]] = {name: [[] for _ in arms[name]] for name in arms}
        turns = [(name, i) for name, each in arms.items() for i in range(len(each))] * LOOKS
        for name, i in rng.sample(turns, len(turns)):
            looks[name][i].append(reader.gb_s(arms[name][i]))
        quiet.append(is_quiet())
        kbs = [(g, number) for g in range(GROUPS) for number in range(KBS)]
        pairs = list(combinations(kbs, 2))
        both: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
        for a, b in rng.sample(pairs, len(pairs)):
            both[a, b] = reader.gb_s(kb(*a) + kb(*b), windows=1)
        everything = reader.gb_s(range(GROUPS * BLOCKS))
        quiet.append(is_quiet())
    return {
        "seed": seed,
        "quiet": quiet,
        "held_out": check(place, (), held_out),
        "misplaced": misplaced(place, [*fitted, *held_out]),
        "placed": len(place),
        "repeated": repeated + more,
        "partner_looks": partner_looks,
        "partners": partners,
        "place": [
            place[page][0] * BLOCKS + place[page][1] if page in place else -1
            for page in range(PAGES)
        ],
        "offsets": offsets,
        "apart": apart,
        "looks": looks,
        "rates": {name: [max(both) for both in each] for name, each in looks.items()},
        "all_banks": everything,
        "every_two": [[*a, *b, round(rate, 3)] for (a, b), rate in both.items()],
        **strides(place, offsets),
    }


def slowest(found: Mapping[str, Any]) -> tuple[int, int]:
    """Of the pairs of kilobytes that should share a channel, how many are each other's slowest?"""
    near: defaultdict[tuple[int, int], list[tuple[float, tuple[int, int]]]] = defaultdict(list)
    for g, a, h, b, rate in found["every_two"]:
        near[g, a].append((rate, (h, b)))
        near[h, b].append((rate, (g, a)))
    partners = {one: {who for _, who in sorted(each)[: GROUPS - 1]} for one, each in near.items()}
    offsets = found["offsets"]
    expected = [
        ((g, c ^ offsets[g]), (h, c ^ offsets[h]))
        for c in range(1, KBS)
        for g, h in combinations(range(GROUPS), 2)
    ]
    return sum(b in partners[a] and a in partners[b] for a, b in expected), len(expected)


def by_distance(found: Mapping[str, Any]) -> dict[int, float]:
    """The median of two kilobytes of different groups, by the XOR of their channels."""
    each: defaultdict[int, list[float]] = defaultdict(list)
    offsets = found["offsets"]
    for g, a, h, b, rate in found["every_two"]:
        if g != h:
            each[a ^ offsets[g] ^ b ^ offsets[h]].append(rate)
    return {xor: median(rates) for xor, rates in sorted(each.items())}


def verdicts(found: Mapping[str, Any]) -> dict[str, bool | None]:
    """None where the map of the banks does not hold, so there is nothing to tell."""
    rates = found["rates"]
    maps = (
        all(found["quiet"])
        and found["placed"] >= PLACED * PAGES
        and "same bank" in found["held_out"]
        and share(found["held_out"], "same bank") > 0.99
        and share(found["held_out"], "other group") < 0.01
        and found["misplaced"] <= 0.001 * found["placed"]
    )
    one, four = rates["16 of a channel"], rates["16 of four channels"]
    two = rates["32 of two channels"]
    told, expected = slowest(found)
    claims = {
        "the 16 banks of the rule share a limit": max(one) < min(four)
        and median(four) > MORE * median(one),
        "another 16 banks have a limit of their own": min(two) > APART * median(one)
        and TWICE[0] <= median(two) / median(one) <= TWICE[1],
        "the limit fits that of a channel": min(one) >= FULL * CHANNEL_GB_S
        and max(one) <= CHANNEL_GB_S,
        "every two kilobytes tell the same": told >= TOLD * expected,
    }
    return {"the map of the banks holds": maps} | {
        claim: holds if maps else None for claim, holds in claims.items()
    }


def show(rates: Iterable[float]) -> str:
    each = sorted(rates)
    return f"{median(each):6.1f} ({each[0]:.1f} to {each[-1]:.1f})"


def report(found: Mapping[str, Any]) -> bool:
    if "stopped" in found:
        print(f"\nseed {found['seed']}: CANNOT TELL, {found['stopped']}")
        return False
    print(
        f"\nseed {found['seed']}: {found['placed']} pages, {found['misplaced']} misplaced", end=", "
    )
    print(f"{found['repeated']} rounds repeated, quiet: {found['quiet']}")
    print("pairs of pages that collided where they should or should not:", found["held_out"])
    print("kilobyte 0 of group 0 is slowest with", end=" ")
    print(", ".join(f"{offset} of group {g + 1}" for g, offset in enumerate(found["offsets"][1:])))
    for name, rates in found["rates"].items():
        print(f"{name:23s} {show(rates)} GB/s")
    print(f"all 256 banks           {found['all_banks']:6.1f} GB/s")
    print("every two kilobytes: {} of {} expected pairs are the slowest".format(*slowest(found)))
    each = [f"{xor}: {rate:.2f}" for xor, rate in by_distance(found).items()]
    print("by the XOR of their channels, GB/s:", ", ".join(each))
    print("first kilobytes of the pages by channel:", found["pages_by_channel"])
    print("runs of 16 pages, by the channels of these:", found["channels_of_16_pages"])
    for claim, holds in verdicts(found).items():
        print(f"{claim}: {'CANNOT TELL' if holds is None else 'YES' if holds else 'NO'}")
    return all(verdicts(found).values())


def main() -> int:
    found: list[dict[str, Any]] = []
    seeds, spare = [int(seed) for seed in sys.argv[1:]] or list(SEEDS), list(SPARE)
    with display_on():
        environment = check_state()
        while seeds:
            seed = seeds.pop(0)
            started = time.monotonic()
            try:
                found.append(json.loads(json.dumps(run(seed))))
            except RuntimeError as problem:  # other programs kept the memory busy
                found.append({"seed": seed, "stopped": str(problem)})
            print(f"seed {seed} took {(time.monotonic() - started) / 60:.1f} min", flush=True)
            if not sys.argv[1:]:
                saved = {"environment": environment, "runs": found}
                OUT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
                if spare and ("stopped" in found[-1] or None in verdicts(found[-1]).values()):
                    seeds.append(spare.pop(0))
    for one in found:
        report(one)
    return 0


if __name__ == "__main__":
    sys.exit(main())
