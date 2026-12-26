from dram_per_token.accuracy import baseline_is_stable


def test_accepts_small_background_changes() -> None:
    assert baseline_is_stable(1.0e9, 1.4e9, seconds=0.4, known_bytes=10_000_000_000)


def test_rejects_a_background_burst_in_either_quiet_period() -> None:
    assert not baseline_is_stable(24e9, 1e9, seconds=0.4, known_bytes=10_000_000_000)
    assert not baseline_is_stable(1e9, 24e9, seconds=0.4, known_bytes=10_000_000_000)
