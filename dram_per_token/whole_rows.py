"""Where is the rest of a row of DRAM?

A row of LPDDR5 holds 2 KB. Experiment 20 found 1 KB of it: one block of 256 bytes in each of four
pages that follow each other. So this compares every two pages that use the same banks, 33 million
pairs, instead of a sample. Two blocks in one bank that do not wait for each other share a row.
The criteria were fixed before the first run; see docs/specs.
"""

import array
import json
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.measure import display_on, load_program, wait_until_quiet
from dram_per_token.row_mates import (
    BLOCKS,
    FITTED,
    HELD_OUT,
    MATES,
    PAGES,
    Pair,
    Place,
    check,
    command,
    fit,
    parse,
    predicted,
    rows,
    share,
    tell,
)

SEEDS = (53, 54)  # 51 and 52: the first run, which missed too many of the known pairs
STEP = 16  # what to XOR the four known block numbers with, for the other four
REST = tuple(mate ^ STEP for mate in MATES)
ROW = 8  # blocks of 256 bytes
LOOKS = 4  # at every pair before the pairs that may share a row are read again
EIGHT = frozenset((*MATES, *REST))
FOUND = 0.95  # of the pairs that are known to share a row
ENOUGH_PAIRS, ENOUGH_ROWS = 1000, 30  # fewer are too few to tell
OUT = ROOT / "results" / "whole_rows.json"


def settle(place: Place, pairs: Iterable[Pair]) -> Place:
    """Decide on every page again, by all pages that it met.

    `fit` fills one group after the other, so it can leave a page in the wrong one, and such a page
    never waits for the others there. That would look like a row that it shares with all of them.
    """
    votes: defaultdict[int, Counter[tuple[int, int]]] = defaultdict(Counter)
    for a, b, xors in pairs:
        if len(xors) == 1:
            (xor,) = xors
            for page, other in ((a, b), (b, a)):
                if other in place:
                    group, own = place[other]
                    votes[page][group, own ^ xor] += 1
    settled = {}
    for page, vote in votes.items():
        (best, count), *rest = vote.most_common(2)
        if count >= 2 and (not rest or count >= 2 * rest[0][1]):
            settled[page] = best
    return settled


def misplaced(place: Place, pairs: Iterable[Pair]) -> int:
    """Pages that did not collide where they should more often than they did."""
    balance: Counter[int] = Counter()
    for a, b, xors in pairs:
        if a in place and b in place and (xor := predicted(place, a, b)) is not None:
            for page in (a, b):
                balance[page] += 1 if xor in xors else -1
    return sum(value < 0 for value in balance.values())


def together(pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Pages that share rows, directly or through others."""
    parent: dict[int, int] = {}

    def top(page: int) -> int:
        parent.setdefault(page, page)
        while parent[page] != page:
            parent[page] = page = parent[parent[page]]
        return page

    for a, b in pairs:
        parent[top(a)] = top(b)
    found: defaultdict[int, list[int]] = defaultdict(list)
    for page in sorted(parent):
        found[top(page)].append(page)
    return sorted(found.values())


def summarize(place: Place, pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    sets, xors = together(pairs), Counter(place[a][1] ^ place[b][1] for a, b in pairs)
    linked = {frozenset(pair) for pair in pairs}
    known = [
        frozenset((page + i, page + j))
        for page in rows(place)
        for j in range(len(MATES))
        for i in range(j)
    ]

    def numbers(pages: Sequence[int]) -> set[int]:
        return {place[page][1] ^ place[pages[0]][1] for page in pages}

    def whole(pages: Sequence[int]) -> bool:
        """Eight different blocks, the expected ones, and every two of them were seen to match."""
        every = [frozenset((a, b)) in linked for a in pages for b in pages if a < b]
        return len(pages) == ROW and numbers(pages) == EIGHT and all(every)

    larger = [pages for pages in sets if len(pages) > len(MATES)]
    return {
        "known": len(known),
        "known_and_found": sum(pair in linked for pair in known),
        "pairs_by_xor": dict(sorted(xors.items())),
        "sizes": dict(sorted(Counter(map(len, sets)).items())),
        "larger_than_four": len(larger),
        "larger_and_as_expected": sum(
            numbers(pages) <= EIGHT and len(numbers(pages)) == len(pages) for pages in larger
        ),
        "whole": sum(map(whole, sets)),
    }


def verdicts(found: Mapping[str, Any]) -> dict[str, bool | None]:
    """None where there is too little to tell, or the first two do not hold."""
    by_xor = {int(xor): count for xor, count in found["pairs_by_xor"].items()}
    new = {xor: count for xor, count in by_xor.items() if xor not in MATES}
    sizes = {int(size): count for size, count in found["sizes"].items()}
    too_large = sum(count for size, count in sizes.items() if size > ROW)
    further = sum(new.get(xor, 0) for xor in REST) > 0.9 * sum(new.values())
    eight = found["larger_and_as_expected"] > 0.9 * found[
        "larger_than_four"
    ] and too_large <= 0.01 * sum(sizes.values())
    maps = (
        share(found["held_out"], "same bank") > 0.99
        and share(found["held_out"], "other group") < 0.01
        and found["misplaced"] == 0
    )
    finds = found["known_and_found"] > FOUND * found["known"]
    return {
        "the map of the banks holds": maps,
        "pages that are known to share rows are found": finds,
        "more pages share rows, and their blocks are 16 further": further
        if maps and finds and sum(new.values()) >= ENOUGH_PAIRS
        else None,
        "at least eight blocks, 2 KB, share a row": eight
        if maps and finds and found["whole"] >= ENOUGH_ROWS
        else None,
    }


def run(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    with load_program(command(seed)) as process:
        wait_until_quiet()
        fitted = [pair for _ in range(FITTED) for pair in parse(tell(process, "random"))]
        held_out = [pair for _ in range(HELD_OUT) for pair in parse(tell(process, "random"))]
        place = settle(fit(fitted, rng), fitted)
        where = array.array("I", [0xFFFFFFFF] * PAGES)
        for page, (group, xor) in place.items():
            where[page] = group * BLOCKS + xor
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "where"
            path.write_bytes(where.tobytes())
            answer = tell(process, f"within {path}")
    looks = sum(answer["sooner_first"]) / answer["tested"]
    assert looks == LOOKS, f"build/row_mates looks {looks} times; run make"
    pairs = [(a, b) for a, b in answer.pop("mates")]
    return {
        "seed": seed,
        **answer,
        "held_out": check(place, (), held_out),
        "misplaced": misplaced(place, [*fitted, *held_out]),
        "placed": len(place),
        **summarize(place, pairs),
        "place": [list(place.get(page, ())) for page in range(PAGES)],
        "mates": pairs,
    }


def report(found: Mapping[str, Any]) -> None:
    print(f"\nseed {found['seed']}: {found['placed']} pages, {found['misplaced']} misplaced")
    print(f"{found['tested']} pairs of pages with the same banks, ", end="")
    print(f"{found['looked_again']} looked at again, {len(found['mates'])} share a row")
    print(f"known pairs: {found['known_and_found']} of {found['known']} found")
    print("by the XOR of their block numbers:", found["pairs_by_xor"])
    print("pages that share rows, sets by size:", found["sizes"])
    print(f"sets larger than four: {found['larger_than_four']}, ", end="")
    print(f"{found['larger_and_as_expected']} with the expected blocks")
    print(f"sets of the eight expected blocks, all pairs found: {found['whole']}")
    for claim, holds in verdicts(found).items():
        print(f"{claim}: {'CANNOT TELL' if holds is None else 'YES' if holds else 'NO'}")


def main() -> int:
    environment = describe()
    found = []
    with display_on():
        for seed in SEEDS:
            started = time.monotonic()
            found.append(run(seed))
            print(f"seed {seed} took {(time.monotonic() - started) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps({"environment": environment, "runs": found}, separators=(",", ":")))
    for one in found:
        report(json.loads(json.dumps(one)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
