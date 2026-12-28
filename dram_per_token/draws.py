"""Can the server also write eight tokens in a row if it draws them at random?

Most people let the model draw its next token from the likely ones, and so do the makers of both
models here. With src/llama_draw_b13728.patch, the GPU guesses each token from the random number
that the CPU will use, and the CPU checks all eight. This compares three versions of the server:
  answers  writes long answers and short ones, with the settings that the makers recommend
  same     draws with many settings, also with a table that misses many words
The criteria were fixed before the final run; see docs/specs.
"""

import random
import sys

from dram_per_token.awake import BLOCKS, IN_BLOCK, long_texts
from dram_per_token.chain import SEEN
from dram_per_token.chain import texts as chain_texts
from dram_per_token.counters import ROOT
from dram_per_token.kernels import Build
from dram_per_token.kernels_new import FOLDER
from dram_per_token.server import BUILDS, ONE, PLAIN, ROW, Plan, main
from dram_per_token.server import questions as server_questions
from dram_per_token.server import texts as server_texts
from dram_per_token.stages import STAGED
from dram_per_token.stages import texts as stages_texts

OURS = Build(FOLDER / "llama.cpp-b13728-draw" / "build" / "bin", settings=STAGED.settings)
# From the model cards, read on 2026-12-28; what they do not mention stays as llama.cpp has it.
TOLD = {
    "LFM2.5-8B-A1B": ["--temp", "0.2", "--top-k", "80", "--repeat-penalty", "1.05"],
    "MiniCPM5-15B-A2.5B": ["--temp", "1.0", "--top-p", "0.95", "--min-p", "0"],
}
SEED = ["--seed", "38"]


def texts() -> list[int]:
    """Long texts that neither the table, nor a trial, nor an earlier final run has seen."""
    seen = {*SEEN, *chain_texts(), *stages_texts(), *server_texts()}
    left = [text for text in long_texts() if text % 2 == 0 and text not in seen]
    return random.Random(0).sample(left, BLOCKS * IN_BLOCK)


def plan() -> Plan:
    """Version one at a time also uses the new build, whose other patches are the same."""
    return Plan(
        out=ROOT / "results" / "draws.json",
        builds={PLAIN: BUILDS[PLAIN], ONE: OURS, ROW: OURS},
        texts=texts(),
        questions=server_questions(),
        options={setup: [*told, *SEED] for setup, told in TOLD.items()},
        script="server_draws.py",
        parts=("same",),
        drawn=True,
    )


if __name__ == "__main__":
    sys.exit(main(plan()))
