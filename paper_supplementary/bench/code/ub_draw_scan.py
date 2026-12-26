"""UrgencyBench: draw-identity scan. For every expected run (all tasks; a14 core+A+B, stress settings core), compare its
order sizes (q_frac, float32) with those of the reference run the scorer uses (TWAP, first core name) and report the
largest difference in float32 steps (ulps) and the number of rows beyond 1 ulp (the scorer's same_draws tolerance).
Runs made on AVX-only nodes (no AVX2/FMA) round float32 exp differently and show > 1 ulp.

  python ub_draw_scan.py OUT_JSON [PROCS]
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ub_eval import units
from ub_registry import TASKS
from ub_score import find

SETTINGS = {"a14": ("core", "A", "B"), "flat": ("core",), "h60": ("core",), "buy": ("core",)}


def ulps(a, b):
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


def scan(job):
    task, st, draw, names = job
    ref_p = find(task, st, draw, names[0])
    if ref_p is None:
        return task, st, draw, {"ref": None}
    ref = pd.read_parquet(ref_p, columns=["asset", "T", "q_frac"])
    out = {"ref": str(ref_p), "runs": {}}
    for n in names:
        p = find(task, st, draw, n)
        if p is None:
            continue
        try:
            f = pd.read_parquet(p, columns=["asset", "T", "q_frac"])
            same_at = bool(f.asset.equals(ref.asset) and f["T"].equals(ref["T"]))
            u = ulps(f.q_frac.to_numpy(), ref.q_frac.to_numpy())
            out["runs"][n] = {"file": str(p), "asset_T_same": same_at, "max_ulp": int(u.max()), "rows_gt1": int((u > 1).sum())}
        except Exception as e:  # noqa: BLE001
            out["runs"][n] = {"file": str(p), "error": repr(e)[:200]}
    return task, st, draw, out


if __name__ == "__main__":
    jobs = []
    for task, t in TASKS.items():
        for st, tiers in SETTINGS.items():
            names = [x for tier in tiers for u in units(tier) for x in u]
            for draw in t["draws"]:
                jobs.append((task, st, draw, names))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        res = pool.map(scan, jobs, chunksize=1)
    out, summ = {}, {}
    for task, st, draw, r in res:
        out[f"{task}/{st}/{draw}"] = r
        s = summ.setdefault(f"{task}/{st}", {"runs": 0, "gt1ulp": 0, "max_ulp": 0, "bad_asset_T": 0, "errors": 0})
        for v in r.get("runs", {}).values():
            s["runs"] += 1
            if "error" in v:
                s["errors"] += 1
                continue
            s["gt1ulp"] += v["rows_gt1"] > 0
            s["max_ulp"] = max(s["max_ulp"], v["max_ulp"])
            s["bad_asset_T"] += not v["asset_T_same"]
    with open(sys.argv[1], "w") as fh:
        json.dump({"summary": summ, "detail": out}, fh, indent=1)
    print(json.dumps(summ, indent=1))
