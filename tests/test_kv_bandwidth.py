import random

import pytest

from dram_per_token.kv_bandwidth import Run, confidence_interval, marginal_bandwidth

KV_BYTES = 32768
KV_SPEED = 120e9


def run_at(cells: int, noise: float = 0.0) -> Run:
    seconds = 0.009 + cells * KV_BYTES / KV_SPEED  # fixed weights and overhead, then KV
    return Run(cells, 1.32e9 + cells * KV_BYTES, seconds * (1 + noise), 0.0, 0.0)


def test_recovers_the_kv_speed_despite_a_fixed_cost() -> None:
    runs = [run_at(cells) for cells in (250, 5000, 10000, 15000)]
    assert marginal_bandwidth(runs) == pytest.approx(KV_SPEED)


def test_interval_covers_the_true_speed_and_widens_with_noise() -> None:
    rng = random.Random(1)
    calm, noisy = (
        confidence_interval(
            [[run_at(c, rng.gauss(0, s)) for _ in range(4)] for c in (250, 5000, 10000, 15000)],
            draws=500,
        )
        for s in (0.002, 0.03)
    )
    assert calm[0] < KV_SPEED < calm[1]
    assert noisy[1] - noisy[0] > calm[1] - calm[0]
