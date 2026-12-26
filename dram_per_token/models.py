"""The dense model of the experiments, and how to start it."""

from dram_per_token.counters import ROOT
from dram_per_token.measure import SANDBOX

LARGE = ROOT / "build" / "models" / "Qwen2.5-3B-Instruct-8bit"
SMALL = ROOT / "build" / "models" / "Qwen2.5-0.5B-Instruct-4bit"  # writes the drafts
PYTHON = ROOT / "build" / "mlx-lm-env" / "bin" / "python"


def command(bits: int) -> list[str]:
    """The program that runs the large model in this many bits, without network access."""
    return [
        *("/usr/bin/sandbox-exec", "-p", SANDBOX),
        *("/usr/bin/env", "HF_HUB_OFFLINE=1", "PYTHONDONTWRITEBYTECODE=1"),
        *(str(PYTHON), str(ROOT / "src" / "model_load.py"), str(LARGE), str(SMALL), str(bits)),
    ]
