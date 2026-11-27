"""Nasdaq 2025 study: analysis as fixed in configs/n25_prereg.yaml (BRACE_ROOT=../BRACE_N25).

  python -m brace.exp.n25_analysis        -> results/n25/summary.json and CSV tables

Unit of inference: training seed. Per (evaluation set, policy): mean cost and CVaR at 95 % over that policy's
episodes (hs). Group value: mean over seeds with a percentile bootstrap interval. Comparisons: difference of group
means, independent bootstrap of the two groups (5000 resamples, default_rng(0)), Welch t-test on seed values, Holm
over the 6 primary comparisons (and within each secondary family).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from brace.exp import n25 as N
from brace.exp.common import kappa_range
from brace.stats import tests as ST
from brace.utils.common import CONFIGS, RESULTS, save_json

EP = RESULTS / "episodes"
OUT = RESULTS / "n25"
NB = 5000
ALPHA = 0.95
MARGIN = 0.10                                   # hs, "not worse" margin (n25_prereg.yaml)
GROUPS = {"hybrid": ("ppo_es", "qr", ""), "ppo": ("stack", "qr", ""), "es": ("es", "qr", ""),
          "ppo_matched": ("stack", "qr", "it200"), "ppo_qrr": ("stack", "qrr", ""), "brace": ("brace", "qrr", ""),
          "ensemble": ("a4", "qrr", ""), "lnac": ("lnac", "qrr", ""),
          **{m: (m, "qrr", "") for m in N.SCHEDULES}}
SEEDS = {"hybrid": N.S10, "ppo": N.S10, "es": N.S10, "ppo_matched": N.S5, "ppo_qrr": N.S5, "brace": N.S5,
         "ensemble": N.S5, "lnac": N.S5, **{m: [0] for m in N.SCHEDULES}}
PRIMARY = {"test_day": ["e4"], "out_of_time": ["n25_oot"], "held_out_stocks": ["n25_heldout_test", "n25_heldout_oot"]}


def rid(g, s):
    m, f, t = GROUPS[g]
    return N.rid(m, f, t, s)


def cvar(x):
    return ST.cvar(np.asarray(x, float), ALPHA)


def load(set_name, r, cols=("is_hs", "asset", "kappa", "completed")):
    p = EP / set_name / f"{r}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=list(cols))
    if "is_hs" in d:
        d["is_hs"] = d.is_hs.astype(np.float64)       # files store float32; all statistics in float64
    return d


# the perturbation sets were planned for the headline groups and the schedules only (n25.lists)
NOT_PERTURBED = {"ppo_qrr", "brace", "ensemble", "lnac"}


def per_policy(sets):
    """One row per (set, group, seed): mean, CVaR, completion; `missing` lists planned files that are absent."""
    rows, missing = [], []
    for s in sets:
        for g in GROUPS:
            if s in N.PERTURB_SETS and g in NOT_PERTURBED:
                continue
            for sd in SEEDS[g]:
                d = load(s, rid(g, sd))
                if d is None:
                    missing.append(f"{s}/{rid(g, sd)}")
                    continue
                rows.append({"set": s, "group": g, "seed": sd, "run_id": rid(g, sd), "n": len(d), "mean_hs": float(d.is_hs.mean()),
                             "cvar_hs": cvar(d.is_hs.values), "completed": float(d.completed.mean()),
                             **{f"mean_{a}": float(d.is_hs[d.asset == a].mean()) for a in sorted(d.asset.unique())}})
    return pd.DataFrame(rows), missing


def boot_mean(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    m, lo, hi = ST.bootstrap_ci(x, n=NB, seed=0)
    return float(m), float(lo), float(hi)


def boot_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    da = a[rng.integers(0, len(a), (NB, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
    d = da - db
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def seed_values(T, sets, g, col):
    """Per-seed value of a group on one comparison (several sets are pooled by averaging the per-set values)."""
    x = T[T["set"].isin(sets) & (T.group == g)].groupby("seed")[col].mean()
    return x.sort_index().values


def comparisons(T, ref, other, label):
    rows = []
    for name, sets in PRIMARY.items():
        for col, measure in (("mean_hs", "mean cost"), ("cvar_hs", "CVaR")):
            a, b = seed_values(T, sets, ref, col), seed_values(T, sets, other, col)
            if len(a) < 2 or len(b) < 2:
                continue
            d, lo, hi = boot_diff(a, b)
            _, p = ST.welch(a, b)
            rows.append({"family": label, "setting": name, "measure": measure, "ref": ref, "other": other, "n_ref": len(a),
                         "n_other": len(b), "ref_mean": float(a.mean()), "other_mean": float(b.mean()), "diff": d,
                         "ci_lo": lo, "ci_hi": hi, "welch_p": float(p)})
    C = pd.DataFrame(rows)
    if len(C):
        C["p_holm"] = ST.holm(C.welch_p.values)
        C["better"] = (C["diff"] < 0) & (C.ci_hi < 0) & (C.p_holm < 0.05)
        C["not_worse"] = C.ci_hi < MARGIN
        C["worse"] = (C["diff"] > 0) & (C.ci_lo > 0) & (C.p_holm < 0.05)
    return C


def group_table(T, sets, name):
    rows = []
    for g in GROUPS:
        m, c = seed_values(T, sets, g, "mean_hs"), seed_values(T, sets, g, "cvar_hs")
        if len(m) == 0:
            continue
        mm, mlo, mhi = boot_mean(m)
        cm, clo, chi = boot_mean(c)
        rows.append({"setting": name, "group": g, "n_seeds": len(m), "mean_hs": mm, "mean_lo": mlo, "mean_hi": mhi,
                     "cvar_hs": cm, "cvar_lo": clo, "cvar_hi": chi})
    return pd.DataFrame(rows)


def kappa_grid():
    """Share of the 10 risk-budget levels where the 95 % upper bound of CVaR is within the budget (as H5)."""
    rows = []
    for g in ("hybrid", "ppo", "es", "ppo_matched"):
        for sd in N.S5:
            d = load("e8", rid(g, sd))
            if d is None:
                continue
            for k, x in d.groupby(d.kappa.round(4)):
                ub = ST.cvar_upper_bound(x.is_hs.values, ALPHA, n=1000)
                rows.append({"group": g, "seed": sd, "kappa": float(k), "n": len(x), "mean_hs": float(x.is_hs.mean()),
                             "cvar_hs": cvar(x.is_hs.values), "cvar_ub": float(ub), "satisfied": bool(ub <= k)})
    return pd.DataFrame(rows)


def relative_to_twap(T, sets):
    rows = []
    for s in sets:
        tw = T[(T["set"] == s) & (T.group == "twap")].mean_hs
        if not len(tw):
            continue
        for g in GROUPS:
            x = T[(T["set"] == s) & (T.group == g)].mean_hs.values - float(tw.iloc[0])
            if len(x):
                m, lo, hi = boot_mean(x)
                rows.append({"set": s, "group": g, "n_seeds": len(x), "delta_twap": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def compute_table():
    rows = []
    for g in GROUPS:
        ts, ep = [], []
        for sd in SEEDS[g]:
            p = RESULTS / "runs" / "train_hist" / f"{rid(g, sd)}.json"
            if not p.exists():
                continue
            j = json.load(open(p))
            ts.append(j["time_sec"])
            h = j.get("history") or []
            if h and "episodes" in h[-1]:
                ep.append(h[-1]["episodes"])
            elif h and "it" in h[-1]:
                ep.append((h[-1]["it"] + 1) * 1024)
        if ts:
            rows.append({"group": g, "n": len(ts), "train_sec_mean": float(np.mean(ts)), "episodes_mean": float(np.mean(ep)) if ep else float("nan")})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_sets = N.PRIMARY_SETS + N.UNSEEN_SETS + N.SHIFT_SETS + N.PERTURB_SETS
    T, missing = per_policy(all_sets)
    T.to_csv(OUT / "per_policy.csv", index=False)
    res = {"missing": missing, "n_rows": len(T), "kappa_range": {k: v for k, v in kappa_range().items() if k != "experts"}}
    # primary and secondary comparison families
    fam = {"primary": ("hybrid", "ppo"), "vs_es": ("hybrid", "es"), "vs_ppo_matched": ("hybrid", "ppo_matched"),
           "es_vs_ppo": ("es", "ppo")}
    Cs = []
    for label, (a, b) in fam.items():
        C = comparisons(T, a, b, label)
        if len(C):
            Cs.append(C)
            res[label] = {"n_better": int(C.better.sum()), "n_not_worse": int(C.not_worse.sum()), "n_worse": int(C.worse.sum()),
                          "n": len(C), "rows": C.to_dict("records")}
    if Cs:
        pd.concat(Cs).to_csv(OUT / "comparisons.csv", index=False)
    if "primary" in res:
        p = res["primary"]
        res["headline_supported"] = bool(p["n"] == 6 and p["n_better"] >= 3 and p["n_not_worse"] == 6)
    G = pd.concat([group_table(T, sets, name) for name, sets in PRIMARY.items()] +
                  [group_table(T, [s], s) for s in N.UNSEEN_SETS + N.SHIFT_SETS + N.PERTURB_SETS])
    G.to_csv(OUT / "groups.csv", index=False)
    res["groups"] = G.to_dict("records")
    # out-of-time per stock (amendment of 2026-11-12 01:40)
    ps = []
    for s in ("e4", "n25_oot"):
        for a in [c[5:] for c in T.columns if c.startswith("mean_") and c != "mean_hs"]:
            for g in ("hybrid", "ppo", "es", "ppo_matched", "ac_cal", "twap"):
                x = T[(T["set"] == s) & (T.group == g)][f"mean_{a}"].dropna().values
                if len(x):
                    m, lo, hi = boot_mean(x)
                    ps.append({"set": s, "asset": a, "group": g, "n_seeds": len(x), "mean_hs": m, "lo": lo, "hi": hi})
    pd.DataFrame(ps).to_csv(OUT / "per_stock.csv", index=False)
    res["per_stock"] = ps
    K = kappa_grid()
    if len(K):
        K.to_csv(OUT / "kappa_grid.csv", index=False)
        frac = K.groupby(["group", "seed"]).satisfied.mean().reset_index()
        res["risk_budget"] = {g: {"fraction_mean": float(x.satisfied.mean()), "per_seed": [float(v) for v in x.satisfied], "n_seeds": len(x)}
                              for g, x in frac.groupby("group")}
        res["risk_budget_curve"] = K.groupby(["group", "kappa"]).agg(cvar_hs=("cvar_hs", "mean"), mean_hs=("mean_hs", "mean"),
                                                                    satisfied=("satisfied", "mean")).reset_index().to_dict("records")
    R = relative_to_twap(T, N.UNSEEN_SETS)
    R.to_csv(OUT / "unseen_vs_twap.csv", index=False)
    res["unseen_vs_twap"] = R.to_dict("records")
    Cp = compute_table()
    Cp.to_csv(OUT / "compute.csv", index=False)
    res["compute"] = Cp.to_dict("records")
    res["completed_min"] = float(T.completed.min()) if len(T) else float("nan")
    res["prereg_amendments"] = len(yaml.safe_load(open(CONFIGS / "n25_prereg.yaml")).get("amendments", []))
    save_json(res, OUT / "summary.json")
    print(f"n25 analysis: {len(T)} (set, policy) rows, {len(missing)} missing; headline supported: {res.get('headline_supported')}")
    return res


if __name__ == "__main__":
    main()
