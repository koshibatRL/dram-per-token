from dram_per_token.counters import CounterLog
from dram_per_token.moe_time import Call
from dram_per_token.trace import CPU, GPU, MARGIN_NS, events

MS = 1_000_000
START = 100 * MS
TAKES_IN = "draft model, takes in what the target model computed"


def test_events_show_what_one_answer_did() -> None:
    times = [START + ms * MS for ms in range(-10, 31)]
    steady = [ms * 150_000_000 for ms in range(len(times))]  # 150 GB/s
    log = CounterLog(times, {"gpu_rd": steady, "gpu_wr": [0] * len(times)})
    calls = [
        Call(False, 512, -8.0, -6.0, [(-7.0, -6.0)]),  # the prompt, before the picture starts
        Call(True, -4, 1.0, 2.0, [(2.0, 4.0)]),
        Call(False, 4, 5.0, 6.0, [(6.0, 16.0)]),
    ]
    found = events(1, "title", log, calls, START, START + 20 * MS)
    spans = {(x["tid"], x["name"]): x for x in found if x["ph"] == "X"}
    assert set(spans) == {
        (tid, name) for tid in (CPU, GPU) for name in (TAKES_IN, "target model, 4 tokens")
    }
    check = spans[GPU, "target model, 4 tokens"]
    assert check["args"] == {"GB read": 1.5, "GB/s": 150.0}
    assert (check["ts"], check["dur"]) == (MARGIN_NS / 1e3 + 6000, 10_000)
    rates = {x["args"]["GB/s"] for x in found if x["ph"] == "C" and x["name"] == "GPU reads DRAM"}
    assert rates == {150.0}
