"""v3 W1a (PLAN_V3.md): deep (10-level) books of every registered event row of one asset of the fresh IEX market.

  python deep_build.py TICKER     -> brace_v3/roots/fresh_deep/deep_<TICKER>.npz (+ gate G1 in deep_<TICKER>.json)
Needs BRACE_ROOT = review_A13/roots/fresh/markets/iexfresh and PYTHONPATH = <v3 code>/src:<review_A13>/scripts.
"""
import json
import sys
from pathlib import Path

import numpy as np

A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = Path("/wd/users/s24124/brace_v3/roots/fresh_deep")
REG = A13 / "roots/fresh/markets/iexfresh/data/processed"


def main(tk):
    from fresh_build import DAYS_JSON, market_cfg
    import os
    from brace.v3.depth import build_deep, build_deep_lowmem
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"deep_{tk}.npz"
    if p.exists():
        print(f"{tk}: exists")
        return
    cfg = market_cfg(json.load(open(DAYS_JSON))["days"])
    if os.environ.get("V3_DEEP_LOWMEM") == "1":         # 2 Dec: INTC needs > 117 GB with build_deep
        r = build_deep_lowmem(tk, REG / f"events_{tk}.parquet", cfg, OUT)
    else:
        r = build_deep(tk, REG / f"events_{tk}.parquet", cfg)
    (OUT / f"deep_{tk}.json").write_text(json.dumps(r["gate"], indent=1))
    print(tk, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    tmp = OUT / f".deep_{tk}.tmp.npz"
    np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
    tmp.replace(p)
    for k in ("dq", "dqp"):
        (OUT / f".deep_{tk}.{k}.npy").unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1])
