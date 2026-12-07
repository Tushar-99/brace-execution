"""v3: deep_windows_lowmem gives the same deep windows as deep_windows (assets given on the command line).

  python test_deepwin_lowmem.py SET_SPEC_JSON B TICKER [TICKER ...]   -> prints IDENTICAL or DIFFERENT (exit 3)
"""
import json
import sys
from pathlib import Path

import numpy as np

from deep_windows import OUT, REG, WIN


def main(spec_json, B, *only):
    from brace.replay.replay import BURN_IN
    from brace.v3.depth import deep_windows, deep_windows_lowmem
    spec = json.load(open(spec_json))
    B = int(B)
    z = np.load(WIN / f"{spec['name']}_{B}.npz")
    win = {k: z[k] for k in z.files}
    only = set(only)
    a = deep_windows(spec, win, REG, OUT, B, BURN_IN, only=only)
    b = deep_windows_lowmem(spec, win, REG, OUT, B, BURN_IN, only=only)
    A = len(spec["assets"])
    eps = [i for i in range(B) if spec["assets"][i % A] in only]
    rows = int(sum(win["end"][e] - win["start"][e] for e in eps))
    same = (a["qd"].dtype == b["qd"].dtype and np.array_equal(a["qd"], b["qd"]) and np.array_equal(a["q0d"], b["q0d"])
            and a["gate"] == b["gate"])
    print(f"{sorted(only)}: {len(eps)} episodes, {rows} rows, gate {a['gate']} / {b['gate']}: "
          f"{'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
    sys.exit(0 if same else 3)


if __name__ == "__main__":
    main(*sys.argv[1:])
