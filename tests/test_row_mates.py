import random

import pytest

from dram_per_token.measure import load_program
from dram_per_token.row_mates import (
    BLOCKS,
    FITTED,
    MATES,
    OTHER_ROWS,
    PLAIN,
    STRIPES,
    TOGETHER,
    Pair,
    command,
    fit,
    orders,
    send_orders,
    tell,
)


def test_places_are_found_although_some_pairs_are_misread() -> None:
    rng = random.Random(1)
    pages = 8192
    truth = [(rng.randrange(4), rng.randrange(BLOCKS)) for _ in range(pages)]
    pairs: list[Pair] = []
    for _ in range(FITTED):
        order = rng.sample(range(pages), pages)
        for a, b in zip(order[::2], order[1::2], strict=True):
            (group_a, xor_a), (group_b, xor_b) = truth[a], truth[b]
            found = {xor_a ^ xor_b} if group_a == group_b else set()
            if rng.random() < 0.003:
                found ^= {rng.randrange(BLOCKS)}
            pairs.append((a, b, frozenset(found)))
    place = fit(pairs, rng, pages)
    assert len(place) > 0.95 * pages
    wrong = 0
    for _ in range(5000):
        a, b = rng.sample(sorted(place), 2)
        same = truth[a][0] == truth[b][0]
        right = (place[a][0] == place[b][0]) == same
        wrong += not right or (same and place[a][1] ^ place[b][1] != truth[a][1] ^ truth[b][1])
    assert wrong < 50


def test_orders_hold_the_same_blocks_and_only_one_keeps_rows_together() -> None:
    found = orders([0, 4, 5000], random.Random(1))
    assert len(found[TOGETHER]) == 3 * len(MATES) * BLOCKS
    assert found[PLAIN] == sorted(found[TOGETHER])
    assert all(sorted(order) == found[PLAIN] for order in found.values())
    # In turns of 4 KB, the four blocks of a row are never more than 16 KB apart.
    where = {block: i for i, block in enumerate(found[STRIPES])}
    for i in range(0, len(found[TOGETHER]), 4):
        spots = [where[block] for block in found[TOGETHER][i : i + 4]]
        assert max(spots) - min(spots) < 64
    for name, together in ((TOGETHER, 1), (OTHER_ROWS, 4)):
        for i in range(0, len(found[name]), 4):
            pages, blocks = zip(
                *(divmod(one, BLOCKS) for one in found[name][i : i + 4]), strict=True
            )
            assert len(set(pages)) == 4
            banks = {block ^ MATES[p - pages[0]] for p, block in zip(pages, blocks, strict=True)}
            assert len(banks) == together


@pytest.mark.parametrize("name", [TOGETHER, OTHER_ROWS, STRIPES])
def test_the_gpu_reads_the_blocks_it_is_told(name: str) -> None:
    found = orders([8, 100, 9000], random.Random(1))
    wanted = 0
    for block in found[name]:
        wanted ^= block + 1
    with load_program(command(1)) as process:
        tell(process, "fill")
        send_orders(process, found)
        assert tell(process, f"sum {name.split()[1]}") == {"xor": wanted}
        send_orders(process, {name: found[name][1:]})
        assert tell(process, f"sum {name.split()[1]}") == {"xor": wanted ^ (found[name][0] + 1)}
        assert len(tell(process, f"cold {name.split()[1]} 3")["us"]) == 3
