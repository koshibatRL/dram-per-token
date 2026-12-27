"""Does it help to unpack the weights only once for two tokens that chose the same expert?

Compares a build of llama.cpp of 2026-12-27, the same plus src/llama_kernels_b13728.patch, and that
plus src/llama_shared_b13728.patch, in the same way as kernels.py. The criteria were fixed before
the final run; see docs/specs.
"""

import sys

from dram_per_token.counters import ROOT
from dram_per_token.kernels import Build, compare
from dram_per_token.kernels_new import BUILDS as OLDER
from dram_per_token.kernels_new import FOLDER, PROGRAMS

BUILDS = {name: build for name, build in OLDER.items() if build.programs == PROGRAMS} | {
    "shared": Build(FOLDER / "llama.cpp-b13728-shared" / "build" / "bin", PROGRAMS)
}

if __name__ == "__main__":
    out = ROOT / "results" / "kernels_shared.json"
    sys.exit(compare(BUILDS, out, ["check", "answers", "steps"]))
