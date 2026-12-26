"""v4b (PLAN_V4b_robustness.md): R1-R3 (seed 20261220, Holm over three) and levels -> out/V4B_results.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from brace.replay.pairing import same_draws
from brace.stats.cluster_bootstrap import day_bootstrap
from ptests import cvar95, holm
from v4b_eval import BASE, KT, OVER, V3

NEW, SEED, R = ("rp_fresh2", "rp_fresh3", "rp_fresh4"), 20261220, 10000
CLONE = [n.replace("trun:", "cloneG:") for n in OVER]
AC = [f"{k}:{t}" for t in KT for k in ("ac", "acc")]
NAMES = [BASE] + OVER + CLONE + AC
ix = {"twap": slice(0, 1), "over": slice(1, 11), "clone": slice(11, 21), "sched": [0] + list(range(21, 21 + len(AC)))}


def load(draw):
    root, d = V3 / "roots/fresh_v3", V3 / "out/V4B" / draw
    kref = json.loads((root / "results/prior/kappa_range.json").read_text())["k_ref"]
    with np.load(root / "results/replay_windows" / f"{draw}_4096.npz") as z:
        day = z["meta"][:, 0].astype(int)
    ref, X = None, []
    for n in NAMES:
        f = pd.read_parquet(d / f"{n}.parquet", columns=["is_hs", "asset", "T", "q_frac", "kappa", "policy"])
        ref = f if ref is None else ref
        assert same_draws(f, ref) and f.policy.eq(n).all() and np.isfinite(f.is_hs).all() and len(f) == len(day) == 4096
        assert np.allclose(f.kappa, kref, atol=1e-5, rtol=0)
        X.append(f.is_hs.to_numpy(dtype=np.float64))
    return np.stack(X), day


def analyse(draws):
    """Point levels and joint day resamples, averaged over the draws (same 107 days, so one seed gives the same days)."""
    C, M, BC, BM, days = [], [], [], [], None
    for s in draws:
        X, day = load(s)
        u = np.unique(day)
        assert days is None or np.array_equal(u, days), "the draws must share their trading days"
        days = u
        m, c = day_bootstrap(X, day, SEED, R, device=os.environ.get("BRACE_BOOTSTRAP_DEVICE", "cpu"))
        C.append(cvar95(X)); M.append(X.mean(1)); BC.append(c); BM.append(m)
    C, M, BC, BM = (np.mean(v, 0) for v in (C, M, BC, BM))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    over = BC[:, ix["over"]].mean(1)
    best = int(np.argmin(C[ix["sched"]]))
    comp = {"R1": (C[ix["twap"]].mean(), BC[:, ix["twap"]].mean(1), "TWAP"),
            "R2": (C[ix["clone"]].mean(), BC[:, ix["clone"]].mean(1), "speed-matched clones (cloneG)"),
            "R3": (C[ix["sched"]].min(), BC[:, ix["sched"]].min(1),
                   f"lowest schedule, point estimate {NAMES[ix['sched'][best]]}")}
    p0 = float(C[ix["over"]].mean())
    tests = {k: {"policy_cvar": p0, "comparator_cvar": float(c), "comparator": lab, "diff": p0 - float(c),
                 "ci95": q(over - b), "p_one_sided": float((over - b >= 0).mean())} for k, (c, b, lab) in comp.items()}
    dm = BM[:, ix["over"]].mean(1) - BM[:, 0]
    groups = {"TWAP": ix["twap"], "TWAP + SNES": ix["over"], "speed-matched clones": ix["clone"],
              **{n: [NAMES.index(n)] for n in AC}}
    lev = {g: {"runs": len(C[i]), "mean": float(M[i].mean()), "mean_ci95": q(BM[:, i].mean(1)),
               "cvar95": float(C[i].mean()), "cvar95_ci95": q(BC[:, i].mean(1))} for g, i in groups.items()}
    return {"draws": list(draws), "days": len(days), "orders": 4096 * len(draws), "tests": tests, "levels": lev,
            "mean_vs_twap": {"diff": float(M[ix["over"]].mean() - M[0]), "ci95": q(dm), "p_one_sided": float((dm >= 0).mean())},
            "per_seed_cvar95": {"over": C[ix["over"]].tolist(), "clone": C[ix["clone"]].tolist()},
            "per_seed_mean": {"over": M[ix["over"]].tolist(), "clone": M[ix["clone"]].tolist()}}


if __name__ == "__main__":
    gate = {n: float(np.abs(pd.read_parquet(V3 / "out/V4B/rp_fresh" / f"{n}.parquet", columns=["is_hs"]).is_hs.to_numpy()
                            - pd.read_parquet(V3 / "out/V4D/rp_fresh/h0" / f"{n}.parquet", columns=["is_hs"]).is_hs.to_numpy()).max())
            for n in [BASE] + OVER}
    print("gate (rp_fresh against the stored T20 costs): max |diff|", max(gate.values()), flush=True)
    if max(gate.values()) > 1e-4:
        raise SystemExit(f"GATE FAILED {gate}")
    prim = analyse(NEW)
    holm(prim["tests"])
    res = {"plan": "PLAN_V4b_robustness.md", "seed": SEED, "resamples": R, "gate_max_abs_diff_hs": max(gate.values()),
           "primary": prim, "secondary_rp_fresh": analyse(("rp_fresh",)), "per_draw": {s: analyse((s,)) for s in NEW}}
    (V3 / "out/V4B_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"primary": prim["tests"], "mean": prim["mean_vs_twap"], "rp_fresh": res["secondary_rp_fresh"]["tests"]}, indent=1))
    sys.exit(0)
