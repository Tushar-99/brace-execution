"""UB_beyond_iex.json: share of TWAP's market orders beyond the ten recorded levels on the IEX tasks (primary setting),
from TWAP re-run on the same draws (the reused V4C/V4B TWAP runs did not log it), and the re-run's agreement with the
reused run (reproduction check: per-order cost and holdings)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("/users/home/s24124/ub_fallback/beyond_iex")
V3 = Path("/wd/users/s24124/brace_v3/out")
REUSE = {"IEX-25": V3 / "V4C", "IEX-26": V3 / "V4B"}
DRAWS = {"IEX-25": ["rp_u25", "rp_u25b", "rp_u25c"], "IEX-26": ["rp_fresh2", "rp_fresh3", "rp_fresh4"]}
out = {"note": __doc__, "tasks": {}}
for t, drs in DRAWS.items():
    n = b = 0
    per, ok = {}, True
    for dr in drs:
        c = json.loads((B / t / dr / "run:twap@qrr_s0.counts.json").read_text())
        x = pd.read_parquet(B / t / dr / "run:twap@qrr_s0.parquet")
        y = pd.read_parquet(REUSE[t] / dr / "run:twap@qrr_s0.parquet")
        same = bool((x.asset.values == y.asset.values).all() and (x["T"].values == y["T"].values).all())
        dc = float(np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()).max())
        dh = float(np.abs(np.stack(x.hold.values) - np.stack(y.hold.values)).max())
        good = same and dc <= 1e-3 and dh <= 1e-5
        ok &= good
        per[dr] = {"market_orders": c["orders"], "beyond_record": c["beyond_record"], "beyond_visible": c["beyond_visible"],
                   "max_abs_cost_diff_hs": dc, "max_abs_hold_diff": dh, "exact": dc == 0.0 and dh == 0.0,
                   "within_G3b": good, "mean_is_hs": [float(x.is_hs.mean()), float(y.is_hs.mean())]}
        n, b = n + c["orders"], b + c["beyond_record"]
    out["tasks"][t] = {"beyond_record_share": b / n, "market_orders": n, "reproduces_reused_run": ok, "per_draw": per}
    print(t, f"{100 * b / n:.2f}%", "reproduces", ok, {d: (v["exact"], v["max_abs_cost_diff_hs"]) for d, v in per.items()})
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
