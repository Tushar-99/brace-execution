"""v3 W1a: deep books of the registered replay windows of a fresh set (same episodes) + gate.

  python deep_windows.py SET_SPEC_JSON B   -> brace_v3/roots/fresh_deep/deepwin_<set>_<B>.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = Path("/wd/users/s24124/brace_v3/roots/fresh_deep")
REG = A13 / "roots/fresh/markets/iexfresh/data/processed"
WIN = A13 / "roots/fresh/results/replay_windows"


def main(spec_json, B):
    from brace.replay.replay import BURN_IN
    import os
    from brace.v3.depth import deep_windows, deep_windows_lowmem
    if os.environ.get("V3_DEEPWIN_LOWMEM") == "1":                 # bounded memory (test_deepwin_lowmem.py)
        deep_windows = deep_windows_lowmem
    spec = json.load(open(spec_json))
    name = spec["name"]
    z = np.load(WIN / f"{name}_{B}.npz")
    win = {k: z[k] for k in z.files}
    r = deep_windows(spec, win, REG, OUT, B, BURN_IN)
    (OUT / f"deepwin_{name}_{B}.json").write_text(json.dumps(r["gate"], indent=1))
    print(name, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    np.savez(OUT / f"deepwin_{name}_{B}.npz", qd=r["qd"], q0d=r["q0d"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
