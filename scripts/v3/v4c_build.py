"""v4c (PLAN_V4c_new_days.md): real 10-level books and deep windows of the 97 days of 2025, by the builders of the fresh days.

  BRACE_ROOT=<A13>/roots/u25/markets/iexu25  python v4c_build.py deep TICKER   -> roots/u25_deep/deep_<TICKER>.npz (gate G1)
  BRACE_ROOT=<v3>/roots/u25_v3               python v4c_build.py win NAME      -> roots/u25_deep/deepwin_<NAME>_4096.npz (gate)
"""
import json
import sys
from pathlib import Path

import numpy as np

V3 = Path("/wd/users/s24124/brace_v3")
REG = Path("/wd/users/s24124/BRACE_v2/review_A13/roots/u25/markets/iexu25/data/processed")
OUT = V3 / "roots/u25_deep"


def deep(tk):
    from brace.v3.depth import build_deep_lowmem
    from u25_build import DAYS_JSON, market_cfg
    p = OUT / f"deep_{tk}.npz"
    if p.exists():
        print(f"{tk}: exists")
        return
    r = build_deep_lowmem(tk, REG / f"events_{tk}.parquet", market_cfg(json.load(open(DAYS_JSON))["days"]), OUT)
    (OUT / f"deep_{tk}.json").write_text(json.dumps(r["gate"], indent=1))
    print(tk, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    tmp = OUT / f".deep_{tk}.tmp.npz"
    np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
    tmp.replace(p)
    for k in ("dq", "dqp"):
        (OUT / f".deep_{tk}.{k}.npy").unlink(missing_ok=True)


def win(name, B=4096):
    from brace.replay.replay import BURN_IN
    from brace.v3.depth import deep_windows_lowmem
    spec = json.loads((V3 / f"tasks/v4c_{name}_spec.json").read_text())
    with np.load(V3 / f"roots/u25_v3/results/replay_windows/{name}_{B}.npz") as z:
        w = {k: z[k] for k in z.files}
    r = deep_windows_lowmem(spec, w, REG, OUT, B, BURN_IN)
    (OUT / f"deepwin_{name}_{B}.json").write_text(json.dumps(r["gate"], indent=1))
    print(name, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    np.savez(OUT / f"deepwin_{name}_{B}.npz", qd=r["qd"], q0d=r["q0d"])


if __name__ == "__main__":
    {"deep": deep, "win": win}[sys.argv[1]](sys.argv[2])
