import array
import random
from pathlib import Path

from dram_per_token.measure import load_program
from dram_per_token.row_mates import MATES, PAGES, Pair, Place, command, predicted, tell
from dram_per_token.whole_rows import REST, misplaced, settle, summarize, together, verdicts


def test_pages_are_put_together_through_others() -> None:
    assert together([(1, 2), (5, 6), (2, 3)]) == [[1, 2, 3], [5, 6]]


def rows_of(xors: tuple[int, ...], rows: int) -> tuple[Place, list[tuple[int, int]]]:
    """Every row has a block in as many pages as there are XORs."""
    n, place = len(xors), Place()
    for page in range(rows * n):
        place[page] = (page // n % 4, (page // n * 7 % 64) ^ xors[page % n])
    pairs = [
        (row * n + i, row * n + j) for row in range(rows) for i in range(n) for j in range(i + 1, n)
    ]
    return place, pairs


def judged(xors: tuple[int, ...], held_out: dict[str, tuple[int, int]]) -> list[bool | None]:
    place, pairs = rows_of(xors, 200)
    found = {**summarize(place, pairs), "held_out": held_out, "misplaced": 0}
    return list(verdicts(found).values())


GOOD = {"same bank": (999, 1000), "other group": (1, 1000)}


def test_verdicts_on_known_rows() -> None:
    assert judged((*MATES, *REST), GOOD) == [True, True, True, True]
    assert judged(MATES, GOOD) == [True, True, None, None]
    # The other four somewhere else, or twice as many blocks as fit into 2 KB.
    assert judged((*MATES, *(mate ^ 32 for mate in MATES)), GOOD) == [True, True, False, None]
    wide = (*MATES, *REST, *(mate ^ 32 for mate in (*MATES, *REST)))
    assert judged(wide, GOOD)[3] is None
    assert judged((*MATES, *REST), {**GOOD, "same bank": (98, 100)}) == [False, True, None, None]


def test_sets_that_are_no_rows_do_not_count_as_rows() -> None:
    # Eight pages, but only four different blocks, and only neighbours were seen to match.
    place, _ = rows_of((*MATES, *MATES), 200)
    chain = [(p, p + 1) for p in range(len(place) - 1) if p % 8 < 7]
    found = summarize(place, chain)
    assert (found["sizes"], found["whole"], found["larger_and_as_expected"]) == ({8: 200}, 0, 0)


def test_known_pairs_that_are_not_found_are_noticed() -> None:
    place, pairs = rows_of((*MATES, *REST), 200)
    found = {**summarize(place, pairs[::2]), "held_out": GOOD, "misplaced": 0}
    assert list(verdicts(found).values()) == [True, False, None, None]


def test_a_page_in_the_wrong_group_is_moved_to_its_own() -> None:
    rng = random.Random(2)
    true: Place = {page: (page % 4, rng.randrange(64)) for page in range(400)}
    pairs: list[Pair] = []
    for _ in range(30):
        pages = rng.sample(sorted(true), len(true))
        for a, b in zip(pages[::2], pages[1::2], strict=True):
            xor = predicted(true, a, b)
            pairs.append((a, b, frozenset(() if xor is None else (xor,))))
    wrong = true | {7: (0, 5)}
    assert misplaced(true, pairs) == 0
    assert misplaced(wrong, pairs) == 1
    assert settle(wrong, pairs) == true


def test_every_two_pages_of_a_group_meet_once(tmp_path: Path) -> None:
    """More than 128 pages in a group need several rounds of measurements."""
    rng = random.Random(1)
    sizes = (300, 129, 2, 0)
    pages = rng.sample(range(PAGES), sum(sizes))
    where = array.array("I", [0xFFFFFFFF] * PAGES)
    for group, size in enumerate(sizes):
        for _ in range(size):
            where[pages.pop()] = group * 64 + rng.randrange(64)
    (tmp_path / "where").write_bytes(where.tobytes())
    with load_program(command(5)) as process:
        answer = tell(process, f"within {tmp_path / 'where'}")
    assert answer["tested"] == sum(size * (size - 1) // 2 for size in sizes)
    assert len(answer["mates"]) <= answer["looked_again"]
