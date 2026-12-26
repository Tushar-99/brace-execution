"""v5 gate G3 (PLAN_V5_nasdaq.md): the evaluator extended to the Nasdaq draws (v4d_eval.py, setting a14) reproduces the
stored S1-S3 runs on rp_u25 exactly (out/V4C/rp_u25): TWAP, overlay s0 and its clone.

  python v5_check.py   (after: V4D_OUT=out/V5_G3/rp_u25 v4d_eval.py a14 rp_u25 0 25 and ... 1 25)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
res, ok = {}, True
for n in ("run:twap@qrr_s0", "trun:ov_twap_snes_s0", "cloneG:ov_twap_snes_s0"):
    a = pd.read_parquet(V3 / "out/V5_G3/rp_u25" / f"{n}.parquet")
    b = pd.read_parquet(V3 / "out/V4C/rp_u25" / f"{n}.parquet")
    dc = float(np.abs(a.is_hs.to_numpy() - b.is_hs.to_numpy()).max())
    dh = float(np.abs(np.stack(a.hold.values) - np.stack(b.hold.values)).max())
    res[n] = {"max_abs_cost_diff": dc, "max_abs_hold_diff": dh, "orders": len(a)}
    ok &= len(a) == len(b) == 4096 and dc == 0.0 and dh == 0.0
res["pass"] = bool(ok)
(V3 / "out/V5_G3/gate_G3.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 2)
