import json
import random
import subprocess

import pytest

from dram_per_token.measure import LOAD, Ratio, ask, judge, load_program, ratio
from dram_per_token.read_gap import CONFIGS, fixed_cost_us


def test_every_variant_matches_the_cpu() -> None:
    done = subprocess.run([*LOAD, "--check"], capture_output=True, text=True)
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert len(lines) == 18
    assert [line for line in lines if not line["ok"]] == []


def test_every_setting_reads_the_same_weights() -> None:
    one_pass = {}
    with load_program() as process:
        for name, command in CONFIGS.items():
            answer = ask(process, command)
            one_pass[name] = answer["bytes"] / answer["passes"]
    # llama3.2:1b holds 1,313,251,456 bytes: 33 norms, 128 bytes of rotary factors, the rest Q8_0.
    model = 1_313_251_456 - 33 * 8192 - 128
    assert {size for name, size in one_pass.items() if name.startswith("model")} == {model}
    # Equal matrices leave a remainder that is smaller than one matrix.
    assert all(model - 279_085_056 < size <= model for size in one_pass.values())


def test_ratio_recovers_a_known_difference() -> None:
    rng = random.Random(1)
    slow = [rng.gauss(160, 2) for _ in range(8)]
    fast = [rng.gauss(200, 2) for _ in range(8)]
    found = ratio(slow, fast)
    assert found.low < 0.8 < found.high
    assert judge(found, 0.95) == "below"
    assert judge(Ratio(0.95, 0.94, 0.96), 0.95) == "undecided"


def test_fixed_cost_is_recovered() -> None:
    sizes = (1.1e6, 4.5e6, 17.8e6, 279e6)
    speeds = {size: size / (size / 200 + 7000) for size in sizes}  # 200 GB/s and 7 us each
    cost_us, speed = fixed_cost_us(speeds)
    assert cost_us == pytest.approx(7)
    assert speed == pytest.approx(200)
