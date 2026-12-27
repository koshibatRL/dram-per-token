"""Do our kernels still help in a newer version of llama.cpp?

After v1.2.0, llama.cpp itself gained faster kernels for the experts of a few tokens. This compares
v1.2.0, a build of 2026-12-27, and that build plus src/llama_kernels_b13728.patch, in the same way
as kernels.py. The criteria were fixed before the final run; see docs/specs.
"""

import sys

from dram_per_token.counters import ROOT
from dram_per_token.kernels import Build, compare
from dram_per_token.moe import SERVER

FOLDER = ROOT / "build"
PROGRAMS = FOLDER / "b13728"
BUILDS = {
    "v1.2.0": Build(SERVER.parent),
    "b13728": Build(FOLDER / "llama.cpp-b13728" / "build" / "bin", PROGRAMS),
    "b13728 + ours": Build(FOLDER / "llama.cpp-b13728-kernels" / "build" / "bin", PROGRAMS),
}

if __name__ == "__main__":
    sys.exit(compare(BUILDS, ROOT / "results" / "kernels_new.json", ["check", "answers", "steps"]))
