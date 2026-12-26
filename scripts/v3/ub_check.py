"""UrgencyBench gate G3: ub_eval.py reproduces stored runs exactly (cost and holdings, every order).
  python ub_check.py NEW_DIR REF_DIR NAME [NAME ...]  -> NEW_DIR/gate_G3.json; exit 2 if any difference
  UB_TOL=1 (amendments 2 and 5, G3b/G3c): pass if per-order cost difference <= 1e-3 hs and holdings difference <= 1e-5"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

new, ref, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
res, ok = {"new": str(new), "ref": str(ref)}, True
tc, th = (1e-3, 1e-5) if os.environ.get("UB_TOL") else (0.0, 0.0)
for n in names:
    a, b = pd.read_parquet(new / f"{n}.parquet"), pd.read_parquet(ref / f"{n}.parquet")
    dc = float(np.abs(a.is_hs.to_numpy() - b.is_hs.to_numpy()).max())
    dh = float(np.abs(np.stack(a.hold.values) - np.stack(b.hold.values)).max())
    res[n] = {"max_abs_cost_diff": dc, "max_abs_hold_diff": dh, "orders": len(a)}
    ok &= len(a) == len(b) and dc <= tc and dh <= th
res["pass"] = bool(ok)
res["tolerance"] = {"cost_hs": tc, "hold": th} if os.environ.get("UB_TOL") else "exact"
(new / "gate_G3.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 2)
