"""v4c (PLAN_V4c_new_days.md): S1-S3 on the 97 days of 2025, real 10-level book -> out/V4C_results.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
from a13stats import frontier_D  # noqa: E402
from brace.replay.pairing import same_draws  # noqa: E402
from brace.stats.cluster_bootstrap import day_bootstrap  # noqa: E402
from ptests import cvar95, holm  # noqa: E402
from v4_frontier import FR  # noqa: E402
from v4b_report import AC, NAMES, V3, ix  # noqa: E402

DRAWS, SEED, R = ("rp_u25", "rp_u25b", "rp_u25c"), 20261221, 10000


def load(draw):
    root, d = V3 / "roots/u25_v3", V3 / "out/V4C" / draw
    kref = json.loads((root / "results/prior/kappa_range.json").read_text())["k_ref"]
    with np.load(root / "results/replay_windows" / f"{draw}_4096.npz") as z:
        day = z["meta"][:, 0].astype(int)
    ref, X = None, []
    for n in NAMES:
        f = pd.read_parquet(d / f"{n}.parquet", columns=["is_hs", "asset", "T", "q_frac", "kappa", "policy", "eval_set"])
        ref = f if ref is None else ref
        assert same_draws(f, ref) and f.policy.eq(n).all() and f.eval_set.eq(draw).all() and np.isfinite(f.is_hs).all()
        assert len(f) == len(day) == 4096 and np.allclose(f.kappa, kref, atol=1e-5, rtol=0)
        X.append(f.is_hs.to_numpy(dtype=np.float64))
    return np.stack(X), day


def analyse(draws):
    C, M, BC, BM, days = [], [], [], [], None
    for s in draws:
        X, day = load(s)
        u = np.unique(day)
        assert days is None or np.array_equal(u, days)
        days = u
        m, c = day_bootstrap(X, day, SEED, R, device=os.environ.get("BRACE_BOOTSTRAP_DEVICE", "cpu"))
        C.append(cvar95(X)); M.append(X.mean(1)); BC.append(c); BM.append(m)
    C, M, BC, BM = (np.mean(v, 0) for v in (C, M, BC, BM))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    o = ix["over"]
    D = {}
    for who in ("over", "clone"):
        for f, j in FR.items():
            pm, pc, bm, bc = M[ix[who]].mean(), C[ix[who]].mean(), BM[:, ix[who]].mean(1), BC[:, ix[who]].mean(1)
            d, ok = frontier_D(pm, pc, M[j], C[j])
            b = np.array([frontier_D(bm[r], bc[r], BM[r, j], BC[r, j]) for r in range(R)])
            D[f"{who}|{f}"] = {"D": float(d), "mean": float(pm), "frontier_mean": float(pm - d), "cvar95": float(pc),
                               "reachable": bool(ok), "ci95": q(b[:, 0]), "p_one_sided": float((b[:, 0] >= 0).mean()),
                               "share_unreachable": float(1 - b[:, 1].mean())}
    tests = {"S1": dict(D["over|both"], claim="frontier regret D < 0, 15 schedules")}
    for t, k, lab in (("S2", "twap", "TWAP"), ("S3", "clone", "speed-matched clones")):
        d = BC[:, o].mean(1) - BC[:, ix[k]].mean(1)
        tests[t] = {"policy_cvar": float(C[o].mean()), "comparator_cvar": float(C[ix[k]].mean()), "comparator": lab,
                    "diff": float(C[o].mean() - C[ix[k]].mean()), "ci95": q(d), "p_one_sided": float((d >= 0).mean())}
    groups = {"TWAP": ix["twap"], "TWAP + SNES": o, "speed-matched clones": ix["clone"], **{n: [NAMES.index(n)] for n in AC}}
    lev = {g: {"runs": len(C[i]), "mean": float(M[i].mean()), "mean_ci95": q(BM[:, i].mean(1)), "cvar95": float(C[i].mean()),
               "cvar95_ci95": q(BC[:, i].mean(1))} for g, i in groups.items()}
    dm = BM[:, o].mean(1) - BM[:, 0]
    return {"draws": list(draws), "days": len(days), "orders": 4096 * len(draws), "tests": tests, "frontier": D, "levels": lev,
            "mean_vs_twap": {"diff": float(M[o].mean() - M[0]), "ci95": q(dm), "p_one_sided": float((dm >= 0).mean())},
            "per_seed_cvar95": {"over": C[o].tolist(), "clone": C[ix["clone"]].tolist()},
            "per_seed_mean": {"over": M[o].tolist(), "clone": M[ix["clone"]].tolist()}}


if __name__ == "__main__":
    prim = analyse(DRAWS)
    holm(prim["tests"])
    res = {"plan": "PLAN_V4c_new_days.md", "seed": SEED, "resamples": R, "primary": prim, "per_draw": {s: analyse((s,)) for s in DRAWS}}
    (V3 / "out/V4C_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"tests": prim["tests"], "frontier": prim["frontier"], "levels": prim["levels"], "mean": prim["mean_vs_twap"]}, indent=1))
