"""v4d code check (not in the plan): setting a14 reproduces the stored v4c runs; flat/thin/thick keep the paths and
order the costs (flat <= thick <= a14 <= thin per order for open-loop policies, selling).  python v4d_check.py DRAW NAME..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
draw, names = sys.argv[1], sys.argv[2:]
ref_dir = V3 / ("out/V4C" if draw.startswith("rp_u25") else "out/V4B") / draw
ok = True
for n in names:
    ref = pd.read_parquet(ref_dir / f"{n}.parquet")
    H = np.stack(ref.hold.values)
    got = {}
    for s in ("a14", "flat", "thin", "thick"):
        f = V3 / "out/V4E" / s / draw / f"{n}.parquet"
        if f.exists():
            got[s] = pd.read_parquet(f)
    for s, g in got.items():
        d_cost = float(np.abs(g.is_hs.to_numpy() - ref.is_hs.to_numpy()).max())
        d_hold = float(np.abs(np.stack(g.hold.values) - H).max())
        print(f"{n} {s}: max|cost - v4c| {d_cost:.2e}  max|hold - v4c| {d_hold:.2e}  mean {g.is_hs.mean():.4f}"
              f" (v4c {ref.is_hs.mean():.4f})")
        open_loop = not n.startswith(("trun:", "cloneG:"))
        if s == "a14":
            ok &= d_cost <= 1e-4 and d_hold <= 1e-4
        elif open_loop:                                  # amendment 1: paths gated for open-loop policies only
            ok &= d_hold <= 1e-4
    c = {s: g.is_hs.to_numpy() for s, g in got.items()}
    for lo, hi in (("flat", "thick"), ("thick", "a14"), ("a14", "thin")):
        if lo in c and hi in c and not n.startswith(("trun:", "cloneG:")):
            v = float((c[lo] - c[hi]).max())
            print(f"{n}: max({lo} - {hi}) = {v:.2e}")
            ok &= v <= 1e-4
print("CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
