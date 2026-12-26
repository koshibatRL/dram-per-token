"""Run the steps of someone's own MLX script on request; started by dram_per_token.profile.

Argument: a Python file with a dictionary `steps` of functions. Each function does one step and
waits for its result, for example with mx.eval. Commands on stdin: "NUMBER MS" or "idle N MS".
"""

import json
import runpy
import sys
from pathlib import Path

from timed import idle, run

script = Path(sys.argv[1]).resolve()
sys.path.append(str(script.parent))  # its neighbours, after our own modules
steps = runpy.run_path(str(script))["steps"]
for step in steps.values():
    for _ in range(3):
        step()  # the first use of a kernel includes building it
print(json.dumps({"steps": list(steps)}), flush=True)
for line in sys.stdin:
    name, *_, duration = line.split()
    if name == "idle":
        result = idle(float(duration))
    else:
        step = list(steps.values())[int(name)]
        result = run(lambda _, step=step: step(), 0, 0, float(duration))
    print(json.dumps(result), flush=True)
