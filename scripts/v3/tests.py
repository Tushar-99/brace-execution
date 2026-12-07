"""v3 phase-1 tests T1-T4 (PLAN_V3.md) and the descriptive levels beside them.

  python tests.py   -> brace_v3/out/phase1_tests.json, phase1_levels.csv
T1 real deep book h=0: BRACE (stack, 10 seeds) CVaR95 < TWAP; T2 the same for BRACE + SNES (5 seeds); T3 real deep
book h=60 s: BRACE < TWAP; T4 interval-VWAP benchmark, registered replay (kappa 18.58 outputs): BRACE < TWAP.
Day-clustered paired bootstrap over the 107 fresh days (10,000 resamples, seed 20261202), one-sided, Holm over T1-T4.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = V3 / "out"
R = 10000
POL = {"TWAP": ["run:twap@qrr_s0"], "BRACE": [f"run:stack@qr_s{i}" for i in range(10)],
       "BRACE + SNES": [f"run:ppo_snes@qr_s{i}" for i in range(5)], "adversarial BRACE": [f"run:brace@qrr_s{i}" for i in range(5)],
       "MMM kT=3": ["mmm:3"], "AC kT=1": ["ac:1"], "AC kT=3": ["ac:3"], "AC kT=6": ["ac:6"]}


def cvar95(x, axis=-1):
    n = x.shape[axis]
    k = max(1, int(np.ceil(0.05 * n)))
    return np.partition(x, n - k, axis=axis)[..., n - k:].mean(axis)


def load_dir(d):
    out = {}
    for lab, runs in POL.items():
        xs = [pd.read_parquet(d / f"{r}.parquet", columns=["is_hs"]).is_hs.values for r in runs if (d / f"{r}.parquet").exists()]
        if len(xs) == len(runs):
            out[lab] = np.stack(xs).astype(np.float64)
    return out


def load_vwap():
    z = np.load(OUT / "W3" / "fresh_orders.npz")
    out = {}
    for lab, runs in POL.items():
        ks = [f"{r}|vwap" for r in runs]
        if all(k in z.files for k in ks):
            out[lab] = np.stack([z[k] for k in ks])
    return out


def main():
    day = np.load(A13 / "roots/fresh/results/replay_windows/rp_fresh_4096.npz")["meta"][:, 0].astype(int)
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([idx[d] for d in rng.choice(days, len(days), replace=True)]) for _ in range(R)]
    conds = {"real deep book, h=0": load_dir(OUT / "W1" / "rp_fresh" / "h0"),
             "real deep book, h=10": load_dir(OUT / "W1" / "rp_fresh" / "h10"),
             "real deep book, h=60": load_dir(OUT / "W1" / "rp_fresh" / "h60"),
             "real deep book, h=inf": load_dir(OUT / "W1" / "rp_fresh" / "hinf"),
             "registered replay": load_dir(A13 / "out_k18" / "E5" / "rp_fresh"),
             "A14 extrapolated deep book, h=0": load_dir(A13 / "out_k18" / "F1" / "rp_fresh" / "h0"),
             "registered replay, VWAP benchmark": load_vwap()}
    levels = []
    for c, D in conds.items():
        for lab, X in D.items():
            ok = ~np.isnan(X).any(0)
            levels.append({"condition": c, "policy": lab, "runs": len(X), "mean_hs": float(X[:, ok].mean()),
                           "cvar95_hs": float(cvar95(X[:, ok]).mean()), "orders": int(ok.sum())})
    pd.DataFrame(levels).to_csv(OUT / "phase1_levels.csv", index=False)
    tests = {"T1": ("real deep book, h=0", "BRACE"), "T2": ("real deep book, h=0", "BRACE + SNES"),
             "T3": ("real deep book, h=60", "BRACE"), "T4": ("registered replay, VWAP benchmark", "BRACE")}
    res = {}
    for t, (c, lab) in tests.items():
        D = conds[c]
        if lab not in D or "TWAP" not in D:
            res[t] = {"condition": c, "policy": lab, "status": "missing data"}
            continue
        X, Y = D[lab], D["TWAP"]
        ok = ~(np.isnan(X).any(0) | np.isnan(Y).any(0))
        pt = float(cvar95(X[:, ok]).mean() - cvar95(Y[:, ok]).mean())
        diffs = np.empty(R)
        for i, ix in enumerate(draws):
            ix = ix[ok[ix]]
            diffs[i] = cvar95(X[:, ix]).mean() - cvar95(Y[:, ix]).mean()
        res[t] = {"condition": c, "policy": lab, "cvar_policy": float(cvar95(X[:, ok]).mean()),
                  "cvar_twap": float(cvar95(Y[:, ok]).mean()), "diff": pt, "ci95": [float(np.percentile(diffs, 2.5)),
                  float(np.percentile(diffs, 97.5))], "p_one_sided": float((diffs >= 0).mean())}
    ps = sorted([(v["p_one_sided"], k) for k, v in res.items() if "p_one_sided" in v])
    m = len(ps)
    run = 0.0
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (m - i) * p))
        res[k]["p_holm"] = run
        res[k]["supported"] = run < 0.05
    (OUT / "phase1_tests.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(pd.DataFrame(levels).pivot_table(index="policy", columns="condition", values="cvar95_hs").round(2).to_string())


if __name__ == "__main__":
    main()
