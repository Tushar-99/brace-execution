"""W2 stage 2 (PLAN_W2.md + amendments 1-2): confirmatory tests of the selected variant V* on U25, sell and buy.

  w2_u25.py [R]   -> out/W2_u25_results.json

T1: mean(V*) - mean(plain BRACE) < 0;  T2: CVaR95(V*) - CVaR95(TWAP) < 0;  T3: D(V*) < 0 against the 12-point AC grid
frontier (not reachable counts at the endpoint, as in the paper). One-sided p; Holm over the 6 tests (3 x 2 sides).
Two-way bootstrap: days resampled (same weights for every method within a side), seeds resampled within method.
Secondary (no correction): V* minus TWAP (mean), minus plain BRACE (CVaR), minus the classical control with V*'s
theta, minus the best baseline of each family at V*'s tail; D against the continuous-order AC grid; trigger share.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402
from analyze import d_dist  # noqa: E402

A = S.A13
R = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
rng = np.random.default_rng(20261129)
SEL, EXP, KAP = (open(A / "tasks/w2/vstar_selected.txt").read().split() + ["", ""])[:3]
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
WIN = A / "roots/u25/results/replay_windows"


def vstar_names():
    if SEL.startswith("kappa_hi:"):
        rid = SEL.split(":", 1)[1]
        return [f"run:{rid}_s{k}" for k in range(5)]
    kind, rest = SEL.split(":", 1)
    rid, par = rest.rsplit(":", 1)
    return [f"{kind}:{rid}_s{k}:{par}" for k in range(5)]


def side_stats(side):
    day = np.load(WIN / f"{side}_4096.npz")["meta"][:, 0].astype(int)
    _, day = np.unique(day, return_inverse=True)
    nd = day.max() + 1
    rw = np.random.default_rng(20261129 + (1 if side.endswith("buy") else 0))
    W = np.vstack([np.ones(nd), np.stack([np.bincount(rw.integers(0, nd, nd), minlength=nd) for _ in range(R)])])
    w = W[:, day]
    cache = {}

    def st(exp, name):
        k = (exp, name)
        if k not in cache:
            x = pd.read_parquet(A / "out" / exp / side / f"{name}.parquet", columns=["is_hs"]).is_hs.to_numpy(np.float64)
            assert len(x) == len(day)
            m, c = S.wstats(x, w)
            cache[k] = {"mean": m, "cvar": c}
        return cache[k]

    def method(exp, names):
        per = {n: st(exp, n) for n in names}
        return {k: S.seed_combine({n: per[n][k] for n in names}, {"m": names}, R, rng)["m"] for k in ("mean", "cvar")}

    def exists(exp, name):
        return (A / "out" / exp / side / f"{name}.parquet").exists()

    return st, method, exists, int(nd)


def summ(a, test=True):
    lo, hi = S.interval(a[1:])
    d = {"est": round(float(a[0]), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    if test:
        d["p_one_sided"] = round(float((a[1:] >= 0).mean()), 4)
    return d


res = {"plan": ["PLAN_W2.md", "PLAN_W2_amend1.md", "PLAN_W2_amend2.md"], "selected": SEL, "exp": EXP,
       "kappa": KAP or None, "R": R, "sides": {}}
ps = {}
for side in ("rp_u25", "rp_u25_buy"):
    st, method, exists, nd = side_stats(side)
    vn = vstar_names()
    V = method(EXP, vn)
    tw = st("W2U", "run:twap@qrr_s0")
    plain = method("W2U", [f"run:stack@qr_s{k}" for k in range(10)])
    snes = method("W2U", [f"run:ppo_snes@qr_s{k}" for k in range(5)])
    grid = {f"ac:{k:g}": (st("W2U", f"ac:{k:g}")["mean"], st("W2U", f"ac:{k:g}")["cvar"]) for k in GRID}
    D, reach = d_dist(V["mean"], V["cvar"], grid)
    out = {"n_days": nd, "vstar": {"mean": round(float(V["mean"][0]), 4), "cvar": round(float(V["cvar"][0]), 4)},
           "T1_mean_vstar_minus_plain": summ(V["mean"] - plain["mean"]),
           "T2_cvar_vstar_minus_twap": summ(V["cvar"] - tw["cvar"]),
           "T3_D_vs_ac_grid": summ(np.where(reach, D, D)), "T3_reachable": bool(reach[0]),
           "sec_mean_vstar_minus_twap": summ(V["mean"] - tw["mean"]),
           "sec_cvar_vstar_minus_plain": summ(V["cvar"] - plain["cvar"]),
           "sec_cvar_vstar_minus_snes": summ(V["cvar"] - snes["cvar"]),
           "sec_mean_vstar_minus_snes": summ(V["mean"] - snes["mean"]),
           "levels": {}}
    for k, name in (("TWAP", "run:twap@qrr_s0"), ("VWAP", "run:vwap@qrr_s0"), ("POV", "run:pov@qrr_s0"),
                    ("Cartea-Jaimungal", "run:cj@qrr_s0"), ("KL-robust AC", "run:a9_kl@qrr_s0"),
                    ("AC (calibrated)", "run:ac_cal@qrr_s0")):
        if exists("W2U", name):
            s = st("W2U", name); out["levels"][k] = {"mean": round(float(s["mean"][0]), 4), "cvar": round(float(s["cvar"][0]), 4)}
    out["levels"]["plain BRACE"] = {"mean": round(float(plain["mean"][0]), 4), "cvar": round(float(plain["cvar"][0]), 4)}
    out["levels"]["BRACE + SNES"] = {"mean": round(float(snes["mean"][0]), 4), "cvar": round(float(snes["cvar"][0]), 4)}
    out["levels"]["V*"] = out["vstar"]
    # continuous-order AC frontier
    acc = {f"acc:{k:g}": (st("W2U", f"acc:{k:g}")["mean"], st("W2U", f"acc:{k:g}")["cvar"]) for k in GRID
           if exists("W2U", f"acc:{k:g}")}
    if len(acc) == len(GRID):
        Dc, rc = d_dist(V["mean"], V["cvar"], acc)
        out["sec_D_vs_continuous_ac"] = summ(Dc); out["sec_D_vs_continuous_ac_reachable"] = bool(rc[0])
    # baseline families: best (lowest mean) among those with CVaR95 <= V*'s, chosen on U25 (favours the baselines)
    fam = {"AC grid": [f"ac:{k:g}" for k in GRID], "continuous AC": [f"acc:{k:g}" for k in GRID],
           "stop-loss AC (trigac)": [f"trigac:{a}:{b}" for a in (3, 6) for b in (2, 4, 6)],
           "adaptive AIM AC (trigacaim)": [f"trigacaim:{a}:{b}" for a in (3, 6) for b in (2, 4, 6)],
           "imbalance-tilted TWAP": ["imbtw:0.2", "imbtw:0.5"],
           "MMM CVaR-optimal (dynamic)": [f"mmm:{k}" for k in (1, 2, 3, 4, 6, 8)],
           "MMM static exponential": [f"mmmexp:{k}" for k in (1, 2, 3, 4, 6, 8)],
           "schedules (TWAP, VWAP, POV, CJ, KL-AC, cal-AC)": ["run:twap@qrr_s0", "run:vwap@qrr_s0", "run:pov@qrr_s0",
                                                             "run:cj@qrr_s0", "run:a9_kl@qrr_s0", "run:ac_cal@qrr_s0"]}
    out["families"] = {}
    for f, names in fam.items():
        names = [n for n in names if exists("W2U", n)]
        if not names:
            out["families"][f] = {"missing": True}
            continue
        lv = {n: (float(st("W2U", n)["mean"][0]), float(st("W2U", n)["cvar"][0])) for n in names}
        ok = [n for n in names if lv[n][1] <= out["vstar"]["cvar"]]
        best_tail = min(names, key=lambda n: lv[n][1])
        entry = {"lowest_tail": {"name": best_tail, "mean": round(lv[best_tail][0], 4), "cvar": round(lv[best_tail][1], 4)}}
        if ok:
            b = min(ok, key=lambda n: lv[n][0])
            entry["best_at_vstar_tail"] = {"name": b, "mean": round(lv[b][0], 4), "cvar": round(lv[b][1], 4),
                                           "vstar_minus_mean": summ(V["mean"] - st("W2U", b)["mean"], False),
                                           "vstar_minus_cvar": summ(V["cvar"] - st("W2U", b)["cvar"], False)}
        else:
            entry["best_at_vstar_tail"] = None          # no member reaches V*'s tail
        out["families"][f] = entry
    # classical control with V*'s theta (triggered variants only)
    if SEL.split(":")[0] in ("trig", "trigaim"):
        th = SEL.rsplit(":", 1)[1]
        ctl = "trigac" if SEL.startswith("trig:") else "trigacaim"
        for kT in (3, 6):
            n = f"{ctl}:{kT}:{th}"
            if exists("W2U", n):
                out[f"sec_vs_{n}"] = {"mean": summ(V["mean"] - st("W2U", n)["mean"], False),
                                      "cvar": summ(V["cvar"] - st("W2U", n)["cvar"], False)}
        # trigger share: orders whose holdings path differs from TWAP's
        h = [np.stack(pd.read_parquet(A / "out" / EXP / side / f"{n}.parquet", columns=["hold"]).hold.values) for n in vn]
        ht = np.stack(pd.read_parquet(A / "out/W2U" / side / "run:twap@qrr_s0.parquet", columns=["hold"]).hold.values)
        out["trigger_share"] = round(float(np.mean([(np.abs(x - ht).max(1) > 1e-6).mean() for x in h])), 4)
    res["sides"][side] = out
    for t in ("T1_mean_vstar_minus_plain", "T2_cvar_vstar_minus_twap", "T3_D_vs_ac_grid"):
        ps[f"{side}|{t}"] = out[t]["p_one_sided"]
# Holm over the 6 tests
o = sorted(ps, key=ps.get)
adj, run = {}, 0.0
for i, k in enumerate(o):
    run = max(run, min(1.0, (len(o) - i) * ps[k]))
    adj[k] = round(run, 4)
res["holm"] = adj
res["supported"] = {k: adj[k] < 0.05 for k in adj}
(S.OUT / "W2_u25_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({"selected": SEL, "holm": adj, **{s: {k: v for k, v in res["sides"][s].items()
      if k.startswith(("T", "vstar", "sec_mean_vstar_minus_twap", "trigger"))} for s in res["sides"]}}, indent=1))
