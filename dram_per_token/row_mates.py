"""Which blocks of 256 bytes lie in the same row of DRAM, and what does reading them together save?

Physical addresses are not visible, but conflicts are. Two pages either never collide, or each block
of one collides with one block of the other: the one whose number differs by a fixed XOR. From many
such pairs of pages follows which bank every block is in. Two blocks that should collide and do not
lie in the same row. The criteria were fixed before the first run; see docs/specs.
"""

import array
import gzip
import json
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dram_per_token.counters import ROOT
from dram_per_token.environment import describe
from dram_per_token.locality import STREAM, above
from dram_per_token.locality import fit as fit_line
from dram_per_token.measure import load_program, wait_until_quiet
from dram_per_token.scatter import hold

SEED = 42  # not that of the first run, which had neither the last two orders nor the matrix loop
PAGES, BLOCKS = 16384, 64  # 256 MB in pages of 16 KB, a page in blocks of 256 bytes
FITTED, HELD_OUT = 24, 8  # random pairings of all pages
GROUPS = 4
CORE = 150  # pages; too few to grow from the wrong ones among them
TRIES = 8
MATES = (0, 9, 6, 15)  # the XOR of block numbers in four pages that follow each other
WINDOW = 4096  # pages, 64 MB; more would slow the GPU down for another reason
ROUNDS = 8
TOGETHER, OTHER_ROWS, APART, PLAIN, STRIPES = (f"read {i}" for i in range(5))
ARMS = {
    TOGETHER: "four blocks of one row",
    OTHER_ROWS: "four blocks of other rows",
    APART: "each block by itself",
    PLAIN: "in order",
    STRIPES: "four pages in turns of 4 KB",
}
OPENING_PJ = 8.8  # per byte; the guess behind the limits of tests 20 and 21, from tests 14 and 18.
# Test 39 did not support it as the price of one opening. Kept: the limits were fixed with it.
STRIPE = 16  # blocks, 4 KB; the XORs of MATES stay below this
SAME_W, MORE_W = 0.15, 0.3  # of the DRAM sensor, at the same traffic

Pair = tuple[int, int, frozenset[int]]
Place = dict[int, tuple[int, int]]  # page: group, and what to XOR its block numbers with


def parse(answer: Mapping[str, Sequence[Sequence[int]]]) -> list[Pair]:
    return [(a, b, frozenset(xors)) for a, b, *xors in answer["pages"]]


def fit(pairs: Iterable[Pair], rng: random.Random, pages: int = PAGES) -> Place:
    """Sort the pages into groups by majority, because about one pair in a hundred is misread."""
    near: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    pairs = list(pairs)

    def score(known: Mapping[int, int]) -> int:
        """Pairs of pages that collide where they should, less those that do not."""
        inside = [(known[a] ^ known[b] in xors) for a, b, xors in pairs if {a, b} <= known.keys()]
        return sum(inside) - 10 * inside.count(False)

    for a, b, xors in pairs:
        if len(xors) == 1:
            (xor,) = xors
            near[a].append((b, xor))
            near[b].append((a, xor))
    free, place = set(range(pages)), Place()
    for group in range(GROUPS):
        grown = max((grow(near, free, rng.choice(sorted(free))) for _ in range(TRIES)), key=score)
        place |= {page: (group, xor) for page, xor in grown.items()}
        free -= set(grown)
    return place


def grow(
    near: Mapping[int, Sequence[tuple[int, int]]], free: set[int], start: int
) -> dict[int, int]:
    known, queue = {start: 0}, [start]
    for page in queue:  # a small core from single pairs
        if len(known) > CORE:
            break
        for other, xor in near.get(page, ()):
            if other in free and other not in known:
                known[other] = known[page] ^ xor
                queue.append(other)
    for _ in range(60):
        votes: defaultdict[int, Counter[int]] = defaultdict(Counter)
        for page, own in known.items():
            for other, xor in near.get(page, ()):
                if other in free:
                    votes[other][own ^ xor] += 1
        following = dict(known)
        for page, vote in votes.items():
            (best, count), *rest = vote.most_common(2)
            if count >= 2 and (not rest or count > 2 * rest[0][1]):
                following[page] = best
            elif page in following and rest and vote[following[page]] <= count / 2:
                del following[page]
        if following == known:
            break
        known = following
    return known


def predicted(place: Place, a: int, b: int) -> int | None:
    """The XOR at which blocks of two pages share a bank, or None if they never do."""
    if place[a][0] != place[b][0]:
        return None
    return place[a][1] ^ place[b][1]


def check(
    place: Place, first_pages: Iterable[int], pairs: Iterable[Pair]
) -> dict[str, tuple[int, int]]:
    """How many pairs of pages collided, of how many, by what the places of the pages predict."""
    run_of = {page + i: page for page in first_pages for i in range(len(MATES))}
    hits: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for a, b, xors in pairs:
        if a not in place or b not in place:
            continue
        xor = predicted(place, a, b)
        kind = "other group" if xor is None else "same bank"
        if a in run_of and run_of[a] == run_of.get(b):
            kind = "same row"
        total[kind] += 1
        hits[kind] += bool(xors) if xor is None else xor in xors
    return {kind: (hits[kind], total[kind]) for kind in total}


def rows(place: Place) -> list[int]:
    """First pages of the runs of four pages whose blocks share their rows."""
    found, page = [], 0
    while page + len(MATES) <= PAGES:
        run = range(page, page + len(MATES))
        if all(p in place for p in run) and all(
            predicted(place, page, p) == xor for p, xor in zip(run, MATES, strict=True)
        ):
            found.append(page)
            page += len(MATES)
        else:
            page += 1
    return found


def orders(first_pages: Sequence[int], rng: random.Random) -> dict[str, list[int]]:
    """The same blocks in five orders; three of them are shuffled within windows of 64 MB."""
    windows: defaultdict[int, list[int]] = defaultdict(list)
    for page in first_pages:
        windows[page // WINDOW].append(page)
    found: dict[str, list[int]] = {name: [] for name in ARMS}
    for pages in windows.values():
        units = [(page, block) for page in pages for block in range(BLOCKS)]
        found[PLAIN] += [
            (page + i) * BLOCKS + block
            for page in pages
            for i in range(len(MATES))
            for block in range(BLOCKS)
        ]
        found[STRIPES] += [
            (page + i) * BLOCKS + block
            for page in pages
            for start in range(0, BLOCKS, STRIPE)
            for i in range(len(MATES))
            for block in range(start, start + STRIPE)
        ]
        for name in (TOGETHER, OTHER_ROWS, APART):
            # The other rows are in the same channel: blocks 0 to 3 of each 1 KB differ in the bank.
            shift = 0 if name == TOGETHER else 1
            groups = [
                [(page + i) * BLOCKS + (block ^ xor ^ (i * shift)) for i, xor in enumerate(MATES)]
                for page, block in units
            ]
            if name == APART:
                groups = [[one] for group in groups for one in group]
            rng.shuffle(groups)
            found[name] += [one for group in groups for one in group]
    return found


def tell(process: "subprocess.Popen[str]", command: str) -> dict[str, Any]:
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(command + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"the load ended after: {command}")
    answer: dict[str, Any] = json.loads(line)
    return answer


def send_orders(process: "subprocess.Popen[str]", found: Mapping[str, Sequence[int]]) -> None:
    with tempfile.TemporaryDirectory() as folder:
        for name, blocks in found.items():
            path = Path(folder) / "order"
            path.write_bytes(array.array("I", blocks).tobytes())
            assert tell(process, f"order {name.split()[1]} {path}")["blocks"] == len(blocks)


def command(seed: int) -> list[str]:
    return [str(ROOT / "build" / "row_mates"), str(seed)]


def interval(values: Sequence[float]) -> tuple[float, float, float]:
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(10_000))
    return statistics.fmean(values), means[250], means[9750]


def picojoules(run: Mapping[str, float]) -> float:
    return run["dram_w"] / run["gb_per_s"] * 1e3


def saved(rounds: Sequence[Mapping[str, Mapping[str, float]]], arm: str, base: str) -> list[float]:
    """Picojoules per byte that an arm needs less than another, in every round."""
    return [picojoules(one[base]) - picojoules(one[arm]) for one in rounds]


def beyond(rounds: Sequence[Mapping[str, Mapping[str, float]]], arm: str) -> list[float]:
    """Watts of the DRAM sensor above the matrix loop with the same traffic, in every round."""
    line = fit_line([one[name] for one in rounds for name in STREAM])
    return [above(one[arm], line) for one in rounds]


def verdicts(result: Mapping[str, Any]) -> dict[str, bool]:
    held_out, neighbours = result["held_out"], result["neighbours"]
    sizes = result["groups"]
    mean = statistics.fmean(saved(result["rounds"], TOGETHER, OTHER_ROWS))
    control = statistics.fmean(saved(result["rounds"], OTHER_ROWS, APART))
    expected = OPENING_PJ * (1 - 1 / len(MATES))
    over = {arm: statistics.fmean(beyond(result["rounds"], arm)) for arm in ARMS}
    return {
        "a page uses 64 of 256 banks, in four groups": all(
            0.23 < size / PAGES < 0.27 for size in sizes
        )
        and share(held_out, "same bank") > 0.99
        and share(held_out, "other group") < 0.01,
        "four pages in a row share their rows": share(neighbours, "same row") < 0.02,
        "reading a row at once saves its openings": 0.5 < mean / expected < 1.25
        and abs(control) < 0.25 * expected,
        "the matrix loop needs no more than rows read at once": abs(over[TOGETHER]) < SAME_W,
        "a plain loop in order needs more": over[PLAIN] - over[TOGETHER] > MORE_W,
        "turns of 4 KB need no more than rows read at once": over[STRIPES] - over[TOGETHER]
        < SAME_W,
    }


def share(counts: Mapping[str, Sequence[int]], kind: str) -> float:
    hits, total = counts[kind]
    return hits / total


def report(result: Mapping[str, Any]) -> None:
    print(f"pages per group: {result['groups']}, unclear: {PAGES - sum(result['groups'])}")
    for name in ("held_out", "neighbours"):
        for kind, (hits, total) in sorted(result[name].items()):
            print(f"{name:10s} {kind:11s} {hits:6d} of {total:6d} pairs of pages collide")
    print(f"{result['runs_of_four']} runs of four pages share their rows; those are read:")
    print("                             GB/s  DRAM sensor  whole computer  above the matrix loop")
    for name, label in {**ARMS, **dict.fromkeys(STREAM, "matrix loop")}.items():
        found = [one[name] for one in result["rounds"]]
        gb, dram, whole = (
            statistics.median(run[key] for run in found)
            for key in ("gb_per_s", "dram_w", "whole_w")
        )
        over = "{:+.2f} W (95% {:+.2f} to {:+.2f})".format(
            *interval(beyond(result["rounds"], name))
        )
        print(f"{label:27s} {gb:5.0f}  {dram:9.2f} W  {whole:12.1f} W  {over}")
    for arm, base in (
        (TOGETHER, OTHER_ROWS),
        (OTHER_ROWS, APART),
        (TOGETHER, PLAIN),
        (STRIPES, PLAIN),
    ):
        mean, low, high = interval(saved(result["rounds"], arm, base))
        watts = [one[base]["whole_w"] - one[arm]["whole_w"] for one in result["rounds"]]
        print(
            f"{ARMS[arm]}, against {ARMS[base]}: saves {mean:.2f} pJ per byte"
            f" (95% {low:.2f} to {high:.2f}); whole computer"
            " {:.2f} W (95% {:.2f} to {:.2f})".format(*interval(watts))
        )
    print(f"expected: {OPENING_PJ * (1 - 1 / len(MATES)):.2f} pJ per byte, and 0")
    for claim, holds in verdicts(result).items():
        print(f"{claim}: {'YES' if holds else 'NO'}")


def main() -> int:
    environment = describe()
    rng = random.Random(SEED)
    with load_program(command(SEED)) as process, load_program() as matrix:
        wait_until_quiet()
        fitted = [pair for _ in range(FITTED) for pair in parse(tell(process, "random"))]
        held_out = [pair for _ in range(HELD_OUT) for pair in parse(tell(process, "random"))]
        beside = [pair for k in (1, 2, 3) for pair in parse(tell(process, f"apart {k}"))]
        place = fit(fitted, rng)
        runs = rows(place)
        send_orders(process, orders(runs, rng))
        programs = dict.fromkeys(ARMS, process) | dict.fromkeys(STREAM, matrix)
        rounds = [
            {name: hold(programs[name], [name]) for name in rng.sample(list(programs), 7)}
            for _ in range(ROUNDS)
        ]
    sizes = Counter(group for group, _ in place.values())
    result = {
        "environment": environment,
        "groups": [sizes[group] for group in range(GROUPS)],
        "held_out": check(place, runs, held_out),
        "neighbours": check(place, runs, beside),
        "runs_of_four": len(runs),
        "rounds": rounds,
    }
    out = ROOT / "results" / "row_mates.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    pages = {
        "place": sorted((page, *where) for page, where in place.items()),
        "runs": runs,
        **{
            name: [(a, b, *sorted(xors)) for a, b, xors in pairs]
            for name, pairs in (("fitted", fitted), ("held_out", held_out), ("beside", beside))
        },
    }
    with gzip.open(ROOT / "results" / "row_mates-pages.json.gz", "wt") as file:
        json.dump(pages, file, separators=(",", ":"))
    print(f"{environment['power']}, display {environment['display']}")
    report(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
