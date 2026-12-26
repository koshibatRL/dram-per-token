import json

import pytest

from dram_per_token.counters import CounterLog
from dram_per_token.decoding import break_even, cycle_ms, judge_speed
from dram_per_token.measure import Ratio
from dram_per_token.trace import MARGIN_NS, events, spans

MS = 1_000_000


def test_a_cycle_is_one_check_and_its_drafts() -> None:
    passes = {"verify 5": 48.0, "draft 4": 14.0}
    assert cycle_ms(4, passes) == 62.0
    # 62 ms buy as much as 3.1 plain tokens of 20 ms: one is free, 2.1 of 4 drafts must be right.
    assert break_even(62.0, 20.0, 4) == pytest.approx(0.525)


def test_speed_is_undecided_when_the_interval_contains_one() -> None:
    assert judge_speed(Ratio(1.1, 1.01, 1.2)) == "FASTER"
    assert judge_speed(Ratio(0.8, 0.7, 0.9)) == "SLOWER"
    assert judge_speed(Ratio(1.0, 0.9, 1.1)) == "UNDECIDED"


def test_steps_follow_each_other_without_gaps() -> None:
    answer = {"t0_ns": 0, "starts": [15, 75], "ends": [60, 120]}
    assert spans(answer, drafting=True) == [
        ("draft", 0, 15),
        ("check", 15, 60),
        ("draft", 60, 75),
        ("check", 75, 120),
    ]
    assert spans(answer, drafting=False) == [("token", 0, 60), ("token", 60, 120)]


def test_the_timeline_carries_the_counted_bytes() -> None:
    # 100 GB/s while drafting for 10 ms, 50 GB/s while checking for 20 ms, nothing around them.
    start = 5 * MARGIN_NS
    rates = [0] * 10 + [100] * 10 + [50] * 20 + [0] * 10
    times = [start - MARGIN_NS + i * MS for i in range(len(rates) + 1)]
    reads = [0]
    for rate in rates:
        reads.append(reads[-1] + rate * MS)
    log = CounterLog(times, {"gpu_rd": reads, "gpu_wr": [0] * len(reads)})
    steps = [("draft", start, start + 10 * MS), ("check", start + 10 * MS, start + 30 * MS)]
    out = json.loads(json.dumps(events(1, "run", log, steps, steps[-1][2])))

    slices = [event for event in out if event["ph"] == "X"]
    assert [(s["name"], s["ts"], s["dur"]) for s in slices] == [
        ("draft", 10_000, 10_000),
        ("check", 20_000, 20_000),
    ]
    assert [s["args"] for s in slices] == [
        {"GB read": 1.0, "GB/s": 100.0},
        {"GB read": 1.0, "GB/s": 50.0},
    ]
    shown = [e["args"]["GB/s"] for e in out if e["ph"] == "C" and e["name"].startswith("GPU reads")]
    assert shown == rates
