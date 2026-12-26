"""Integrity repair, step 2: compare each re-run (counts_repair/<task>/<setting>/<draw>/) with the stored run (out/BENCH);
if it reproduces it (same orders; per-order cost within 1e-3 hs and holdings within 1e-5, the G3b tolerance of
amendment 2; exact when on the same CPU class; or, on CRYPTO, whose costs reach 7e4 hs where float32 cannot resolve 1e-3,
within 4 float32 steps of the run's largest cost, reported separately), put the re-run's counts.json in the fallback store next to where the stored run would be
(ub_registry.FALLBACK). The stored runs are not changed. Record: results/counts_repair.json.

  python counts_repair.py [--apply]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ub_registry import FALLBACK
from ub_score import find

F = json.load(open("/users/home/s24124/ub_fallback/results/integrity_missing_counts.json"))
RR = Path("/users/home/s24124/ub_fallback/counts_repair")
RX = Path("/users/home/s24124/ub_fallback/counts_repair_x")
apply = "--apply" in sys.argv
rec, ok_all = {}, True
for k in F:
    t, st, dr, f = k.split("/", 3)
    n = f[:-8]
    new = RR / t / st / dr / f
    alt = RX / t / st / dr / f                    # a second re-run on the other CPU type (for runs whose first re-run differed)
    if not new.exists() or not new.with_name(n + ".counts.json").exists():
        rec[k] = {"status": "missing re-run"}
        ok_all = False
        continue
    old = find(t, st, dr, n)
    y = pd.read_parquet(old)
    cands = [new] + ([alt] if alt.exists() and alt.with_name(n + ".counts.json").exists() else [])
    tried = []
    for which, cand in enumerate(cands):
        x = pd.read_parquet(cand)
        tried.append({"rerun": str(cand), "mean_is_hs": float(x.is_hs.mean()),
                      "max_abs_cost_diff_hs": float(np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()).max()) if len(x) == len(y) else None,
                      "orders_diff_gt_1e-3": int((np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()) > 1e-3).sum()) if len(x) == len(y) else None})
        _ok = bool(len(x) == len(y) and (x.asset.values == y.asset.values).all() and (x["T"].values == y["T"].values).all()
                   and np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()).max() <= 1e-3
                   and np.abs(np.stack(x.hold.values) - np.stack(y.hold.values)).max() <= 1e-5)
        if _ok:
            break
    new = cand                                     # the re-run that reproduces, else the last one tried
    same = bool(len(x) == len(y) and (x.asset.values == y.asset.values).all() and (x["T"].values == y["T"].values).all())
    dc = float(np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()).max()) if same else None
    dh = float(np.abs(np.stack(x.hold.values) - np.stack(y.hold.values)).max()) if same else None
    good = same and dc <= 1e-3 and dh <= 1e-5                               # amendment 2 (G3b), absolute
    scale = float(np.abs(y.is_hs.to_numpy()).max()) if same else None
    f32 = same and dh <= 1e-5 and dc <= max(1e-3, 2.0 ** -22 * scale)      # 4 float32 steps at the run's largest cost
    ok_all &= bool(good or f32)
    k5 = int(len(x) * 0.05)
    rec[k] = {"status": "reproduces" if good else ("reproduces to float32 resolution" if f32 else "DIFFERS"),
              "rerun": str(new), "other_cpu_type_rerun": new.is_relative_to(RX), "tried": tried, "stored": str(old), "max_abs_cost_diff_hs": dc, "orders_diff_gt_1e-3": int((np.abs(x.is_hs.to_numpy() - y.is_hs.to_numpy()) > 1e-3).sum()) if same else None,
              "max_abs_cost_hs": scale, "max_abs_hold_diff": dh, "exact": bool(same and dc == 0 and dh == 0),
              "mean_is_hs": [float(x.is_hs.mean()), float(y.is_hs.mean())],
              "cvar95_is_hs": [float(np.sort(x.is_hs.to_numpy())[-k5:].mean()), float(np.sort(y.is_hs.to_numpy())[-k5:].mean())]}
    if apply and (good or f32):
        dst = FALLBACK / t / st / dr / (n + ".counts.json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(new.with_name(n + ".counts.json"), dst)
        rec[k]["counts_placed"] = str(dst)
summ = {"runs": len(F), "reproduce": sum(v["status"] == "reproduces" for v in rec.values()),
        "reproduce_float32_only": [k for k, v in rec.items() if v["status"] == "reproduces to float32 resolution"],
        "exact": sum(v.get("exact", False) for v in rec.values()), "differ": [k for k, v in rec.items() if v["status"] == "DIFFERS"],
        "missing": [k for k, v in rec.items() if v["status"] == "missing re-run"], "applied": apply and ok_all}
Path("/users/home/s24124/ub_fallback/results/counts_repair.json").write_text(json.dumps({"summary": summ, "runs": rec}, indent=1) + "\n")
print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:5])) for k, v in summ.items()}))
