"""v3 tests of the amendments and phase 2 (PLAN_V3_amend1.md T5-T6; others as their data arrive).

  python ptests.py t5t6     -> out/T5T6.json   adversarial BRACE vs its twin on U25 (sell, buy), Holm over the two
  python ptests.py g2       -> out/G2.json     gate G2: real deep book h=0 equals the registered replay where no order goes deep
  python ptests.py t7t8     -> out/T7T8.json   W6 (PLAN_V3_phase2.md), Holm over {T7, T8}
  python ptests.py t9t10    -> out/T9T10.json  W2b, U25 at 15 minutes, sell / buy, Holm over {T9, T10}
  python ptests.py t11      -> out/T11.json    W2c dose-response (Spearman, permutation over seeds)
  python ptests.py t12      -> out/T12.json    W3b VWAP-objective BRACE on the interval-VWAP benchmark (PLAN_V3_amend2.md)
  python ptests.py t13      -> out/T13.json    W2a test-time adversary, permutation over 10 + 10 seeds (PLAN_V3_amend3.md)
  python ptests.py t14      -> out/T14.json    L9 equal training budget: BRACE + SNES vs equal-budget BRACE (PLAN_V3_amend4.md)
Day-clustered paired bootstrap over the set's trading days (10,000 resamples), one-sided p = share of resamples with
policy CVaR95 - comparator CVaR95 >= 0; per-run CVaR95 averaged over seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = V3 / "out"
R = 10000


def cvar95(x):
    n = x.shape[-1]
    k = max(1, int(np.ceil(0.05 * n)))
    return np.partition(x, n - k, axis=-1)[..., n - k:].mean(-1)


def load(d, runs):
    return np.stack([pd.read_parquet(Path(d) / f"{r}.parquet", columns=["is_hs"]).is_hs.values for r in runs]).astype(np.float64)


def boot(X, Y, day, seed):
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    rng = np.random.default_rng(seed)
    pt = float(cvar95(X).mean() - cvar95(Y).mean())
    diffs = np.empty(R)
    for i in range(R):
        ix = np.concatenate([idx[d] for d in rng.choice(days, len(days), replace=True)])
        diffs[i] = cvar95(X[:, ix]).mean() - cvar95(Y[:, ix]).mean()
    return {"policy_cvar": float(cvar95(X).mean()), "comparator_cvar": float(cvar95(Y).mean()),
            "policy_mean": float(X.mean()), "comparator_mean": float(Y.mean()), "diff": pt,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_one_sided": float((diffs >= 0).mean()), "days": int(len(days)), "orders": int(X.shape[1])}


def holm(res):
    ps = sorted((v["p_one_sided"], k) for k, v in res.items())
    run = 0.0
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * p))
        res[k]["p_holm"], res[k]["supported"] = run, run < 0.05
    return res


def t5t6():
    res = {}
    for t, s in (("T5_sell", "rp_u25"), ("T6_buy", "rp_u25_buy")):
        d = OUT / "W2" / s
        X = load(d, [f"run:brace@qrr_s{i}" for i in range(5)])
        Y = load(d, [f"run:stack@qrr_s{i}" for i in range(5)])
        day = np.load(A13 / "roots/u25/results/replay_windows" / f"{s}_4096.npz")["meta"][:, 0].astype(int)
        res[t] = boot(X, Y, day, 20261203)
    res = holm(res)
    (OUT / "T5T6.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


FRESH_DAY = A13 / "roots/fresh/results/replay_windows/rp_fresh_4096.npz"
E5 = A13 / "out_k18" / "E5" / "rp_fresh"
W1 = OUT / "W1" / "rp_fresh"


def fresh_days():
    return np.load(FRESH_DAY)["meta"][:, 0].astype(int)


def g2():
    """Gate G2 (PLAN_V3.md): at h = 0, orders whose market orders never reach beyond the visible levels cost exactly what
    the registered replay gives (max |difference| <= 1e-4 hs), TWAP and BRACE checked (here every policy present)."""
    res = {}
    for f in sorted((W1 / "h0").glob("*.parquet")):
        if not (E5 / f.name).exists():
            continue
        a = pd.read_parquet(f)
        b = pd.read_parquet(E5 / f.name, columns=["is_hs"]).is_hs.values
        shallow = ~a["deep_any"].values.astype(bool)
        d = np.abs(a.is_hs.values - b)[shallow]
        res[f.stem] = {"orders_shallow": int(shallow.sum()), "max_abs_diff_hs": float(d.max()) if len(d) else 0.0,
                       "share_deep": float(1 - shallow.mean()), "share_beyond_real": float(a["beyond_real"].mean())
                       if "beyond_real" in a else None}
    must = ["run:twap@qrr_s0"] + [f"run:stack@qr_s{i}" for i in range(10)]
    ok = all(k in res and res[k]["max_abs_diff_hs"] <= 1e-4 for k in must)
    out = {"pass": bool(ok), "max_abs_diff_hs": max(v["max_abs_diff_hs"] for v in res.values()), "policies": res}
    (OUT / "G2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("pass", "max_abs_diff_hs")}), {k: v["share_deep"] for k, v in res.items()})


# ------------------------------------------------------------------ T7, T8: W6 (seed 20261204)
AC_GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
W6 = [f"trun:stack@qr_w6_s{i}" for i in range(10)]


def efficient(pts):
    """analysis_ac_frontier/scripts/frontier_analysis.py: points not dominated by another (mean, cvar), sorted by CVaR95."""
    keep = [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1]) and (q[0] < p[0] or q[1] < p[1]) for q in pts)]
    return sorted(keep, key=lambda p: p[1])


def matched_mean(front, c):
    cs, ms = np.array([p[1] for p in front]), np.array([p[0] for p in front])
    if c < cs[0]:
        return np.nan
    if c >= cs[-1]:
        return float(ms[-1])
    return float(np.interp(c, cs, ms))


def risk_matched(X, ACs, ix):
    c, m = float(cvar95(X[:, ix]).mean()), float(X[:, ix].mean())
    front = efficient([(float(a[ix].mean()), float(cvar95(a[ix]))) for a in ACs])
    return m - matched_mean(front, c), c, m


def t7t8():
    day = fresh_days()
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    rng = np.random.default_rng(20261204)
    draws = [np.concatenate([idx[d] for d in rng.choice(days, len(days), replace=True)]) for _ in range(R)]
    res = {}
    # T7: registered replay, risk-matched against the AC market-order grid (review_A13 out_k18/E5)
    X = load(OUT / "W6" / "rp_fresh", W6)
    ACs = [load(E5, [f"ac:{k}"])[0] for k in AC_GRID]
    full = np.arange(X.shape[1])
    pt, c, m = risk_matched(X, ACs, full)
    diffs = np.array([risk_matched(X, ACs, ix)[0] for ix in draws])
    nan = np.isnan(diffs)
    front = efficient([(float(a.mean()), float(cvar95(a))) for a in ACs])
    res["T7"] = {"w6_mean": m, "w6_cvar": c, "ac_matched_mean": m - pt, "diff": pt,
                 "ci95": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
                 "p_one_sided": float((diffs[~nan] >= 0).sum() / R), "resamples_beyond_frontier": int(nan.sum()),
                 "ac_frontier": [{"mean": p[0], "cvar95": p[1]} for p in front],
                 "rule": "beyond-frontier resamples (W6 CVaR below every AC point) count as below; their number is reported"}
    res["T7"]["ci_entirely_below_0"] = bool(res["T7"]["ci95"][1] < 0)
    # T8: real deep book h = 0, W6 vs TWAP
    X8, Y8 = load(W1 / "h0", W6), load(W1 / "h0", ["run:twap@qrr_s0"])
    res["T8"] = boot_draws(X8, Y8, draws)
    res = holm(res)
    res["T7"]["supported"] = bool(res["T7"]["supported"] and res["T7"]["ci_entirely_below_0"])
    (OUT / "T7T8.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def boot_draws(X, Y, draws):
    ok = ~(np.isnan(X).any(0) | np.isnan(Y).any(0))
    pt = float(cvar95(X[:, ok]).mean() - cvar95(Y[:, ok]).mean())
    diffs = np.empty(len(draws))
    for i, ix in enumerate(draws):
        ix = ix[ok[ix]]
        diffs[i] = cvar95(X[:, ix]).mean() - cvar95(Y[:, ix]).mean()
    return {"policy_cvar": float(cvar95(X[:, ok]).mean()), "comparator_cvar": float(cvar95(Y[:, ok]).mean()),
            "policy_mean": float(X[:, ok].mean()), "comparator_mean": float(Y[:, ok].mean()), "diff": pt,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_one_sided": float((diffs >= 0).mean()), "orders": int(ok.sum())}


# ------------------------------------------------------------------ T9, T10: W2b (seed 20261204)
ADV10 = [f"run:brace@qrr_s{i}" for i in range(5)] + [f"trun:brace@qrr_s{i}" for i in range(5, 10)]
TWIN10 = [f"run:stack@qrr_s{i}" for i in range(5)] + [f"trun:stack@qrr_s{i}" for i in range(5, 10)]


def t9t10():
    res = {}
    for t, s in (("T9_sell", "rp_u25_h15"), ("T10_buy", "rp_u25_h15_buy")):
        d = OUT / "W2B" / s
        day = np.load(V3 / "roots/u25_v3/results/replay_windows" / f"{s}_2048.npz")["meta"][:, 0].astype(int)
        res[t] = boot(load(d, ADV10), load(d, TWIN10), day, 20261204)
        res[t]["twap_cvar"] = float(cvar95(load(d, ["run:twap@qrr_s0"])).mean())
        res[t]["twap_mean"] = float(load(d, ["run:twap@qrr_s0"]).mean())
    res = holm(res)
    (OUT / "T9T10.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ T11: W2c (seed 20261204)
def t11():
    from scipy.stats import spearmanr
    arms = {0.0: (OUT / "W2C" / "rp_fresh", [f"run:stack@qrr_s{i}" for i in range(5)]),
            0.5: (OUT / "W2C" / "rp_fresh", [f"trun:brace@qrr_eps0.5_s{i}" for i in range(5)]),
            1.0: (E5, [f"run:brace@qrr_s{i}" for i in range(5)]),
            2.0: (OUT / "W2C" / "rp_fresh", [f"trun:brace@qrr_eps2_s{i}" for i in range(5)]),
            4.0: (OUT / "W2C" / "rp_fresh", [f"trun:brace@qrr_eps4_s{i}" for i in range(5)])}
    eps, cv, mn, per = [], [], [], {}
    for e, (d, runs) in arms.items():
        X = load(d, runs)
        c = cvar95(X)
        eps += [e] * len(runs); cv += list(c); mn += list(X.mean(1))
        per[str(e)] = {"cvar95_per_seed": [float(v) for v in c], "cvar95": float(c.mean()), "mean": float(X.mean())}
    eps, cv = np.array(eps), np.array(cv)
    rho = float(spearmanr(eps, cv).statistic)
    rng = np.random.default_rng(20261204)
    P = 100000
    perm = np.array([spearmanr(eps, rng.permutation(cv)).statistic for _ in range(P)])
    p = float((perm <= rho).mean())
    res = {"T11": {"spearman_rho": rho, "p_one_sided": p, "permutations": P, "supported": p < 0.05, "arms": per}}
    (OUT / "T11.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ T12: W3b (seed 20261205)
def t12():
    from brace.v3.benchmarks import benchmark_costs, window_benchmarks
    z = np.load(FRESH_DAY)
    win = {k: z[k] for k in z.files}
    T = pd.read_parquet(E5 / "run:twap@qrr_s0.parquet", columns=["T"])["T"].values
    bm = window_benchmarks(win, T, 20.0)
    vw = [f"trun:stack@qr_vwap_s{i}" for i in range(10)]
    def costs(d, runs, k):
        return np.stack([benchmark_costs(x, bm)[k] for x in load(d, runs)])
    X, Y = costs(OUT / "W3B" / "rp_fresh", vw, "vwap"), costs(E5, ["run:twap@qrr_s0"], "vwap")
    day = win["meta"][:, 0].astype(int)
    days = np.unique(day)
    idx = {d: np.flatnonzero(day == d) for d in days}
    rng = np.random.default_rng(20261205)
    draws = [np.concatenate([idx[d] for d in rng.choice(days, len(days), replace=True)]) for _ in range(R)]
    r = boot_draws(X, Y, draws)
    r["supported"] = r["p_one_sided"] < 0.05
    lv = {}
    for lab, (d, runs) in {"VWAP-trained BRACE": (OUT / "W3B" / "rp_fresh", vw), "TWAP": (E5, ["run:twap@qrr_s0"]),
                           "BRACE": (E5, [f"run:stack@qr_s{i}" for i in range(10)])}.items():
        for k in ("arrival", "vwap"):
            C = costs(d, runs, k)
            ok = ~np.isnan(C).any(0)
            lv[f"{lab} | {k}"] = {"mean": float(C[:, ok].mean()), "cvar95": float(cvar95(C[:, ok]).mean())}
    res = {"T12": r, "levels": lv, "vwap_defined_share": float(np.isfinite(bm["vwap"]).mean())}
    (OUT / "T12.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ T13: W2a (exact permutation over 10 + 10 seeds)
def t13():
    from itertools import combinations
    d = OUT / "W2a"
    adv = [f"run_brace@qrr_s{i}" for i in range(5)] + [f"main_brace@qrr_s{i}" for i in range(5, 10)]
    twin = [f"run_stack@qrr_s{i}" for i in range(5)] + [f"main_stack@qrr_s{i}" for i in range(5, 10)]
    res = {}
    for m in (1, 2, 4):
        a = np.array([json.loads((d / f"{n}__eps{m}.json").read_text())["adversarial"]["cvar95"] for n in adv])
        b = np.array([json.loads((d / f"{n}__eps{m}.json").read_text())["adversarial"]["cvar95"] for n in twin])
        allv = np.concatenate([a, b])
        obs = a.mean() - b.mean()
        tot = allv.sum()
        stats = np.array([(s := allv[list(c)].sum()) / 10 - (tot - s) / 10 for c in combinations(range(20), 10)])
        p = float((stats <= obs + 1e-12).mean())
        res[f"T13_m{m}"] = {"adv_worst_cvar": float(a.mean()), "twin_worst_cvar": float(b.mean()), "diff": float(obs),
                            "p_one_sided": p, "splits": int(len(stats))}
    res = holm(res)
    table = []
    for f in sorted(d.glob("*.json")):
        j = json.loads(f.read_text())
        table.append({"policy": j["policy"], "m": j["eps_mult"], "clean_mean": j["clean"]["mean"],
                      "clean_cvar95": j["clean"]["cvar95"], "adv_mean": j["adversarial"]["mean"],
                      "adv_cvar95": j["adversarial"]["cvar95"]})
    pd.DataFrame(table).to_csv(OUT / "W2a_table.csv", index=False)
    (OUT / "T13.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ T14: L9 equal training budget (PLAN_V3_amend4.md)
def t14():
    X = load(E5, [f"run:ppo_snes@qr_s{i}" for i in range(5)])
    eqb = [f"trun:stack@qr_eqb_s{i}" for i in range(10)]
    Y = load(OUT / "L9" / "rp_fresh", eqb)
    r = boot(X, Y, fresh_days(), 20261206)
    r["supported"] = r["p_one_sided"] < 0.05
    lv = {}
    for lab, (d, runs) in {"equal-budget BRACE (215 it.)": (OUT / "L9" / "rp_fresh", eqb),
                           "BRACE (20 it.)": (E5, [f"run:stack@qr_s{i}" for i in range(10)]),
                           "BRACE + SNES": (E5, [f"run:ppo_snes@qr_s{i}" for i in range(5)]),
                           "TWAP": (E5, ["run:twap@qrr_s0"])}.items():
        Z = load(d, runs)
        lv[lab] = {"runs": len(runs), "mean": float(Z.mean()), "cvar95": float(cvar95(Z).mean()),
                   "cvar95_per_run": [float(c) for c in cvar95(Z)]}
    res = {"T14": r, "levels": lv}
    (OUT / "T14.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def t15():
    """PLAN_V3_W1c.md: T15-T17 on the real 10-level book at h = 0 (W1 setting of T1), seed 20261207, Holm over three."""
    sel = json.loads((OUT / "W1c" / "selection.json").read_text())
    w1c = [f"trun:w1c_{sel['arm']}_s{i}_it{sel['iteration']}" for i in range(10)]
    d0 = W1 / "h0"
    X = load(d0, w1c)
    comps = {"T15": ("TWAP", ["run:twap@qrr_s0"]), "T16": ("BRACE (v2, 10 seeds)", [f"run:stack@qr_s{i}" for i in range(10)])}
    acv = sel["ac_val"]
    if acv["policy"] != "run:twap@qrr_s0":
        comps["T17"] = (f"AC-val ({acv['label']})", [acv["policy"]])
    res = {}
    for t, (lab, runs) in comps.items():
        res[t] = boot(X, load(d0, runs), fresh_days(), 20261207)
        res[t]["comparator"] = lab
    res = holm(res)
    if "T17" not in res:
        res["T17"] = {"same_as": "T15", "note": "AC-val is TWAP (PLAN_V3_W1c.md: reported once)"}
    lv = {}
    for h in ("h0", "h10", "h60", "hinf"):
        d = W1 / h
        if all((d / f"{r}.parquet").exists() for r in w1c):
            Z = load(d, w1c)
            lv[h] = {"runs": 10, "mean": float(Z.mean()), "cvar95": float(cvar95(Z).mean()),
                     "cvar95_per_run": [float(c) for c in cvar95(Z)]}
    out = {"selection": sel, "policies": w1c, "tests": res, "w1c_levels_by_half_life": lv}
    (OUT / "T15T17.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"t5t6": t5t6, "g2": g2, "t7t8": t7t8, "t9t10": t9t10, "t11": t11, "t12": t12, "t13": t13, "t14": t14, "t15": t15}[sys.argv[1]]()
