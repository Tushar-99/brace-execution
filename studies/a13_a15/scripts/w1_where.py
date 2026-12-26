"""W1 (PLAN_W1.md, post hoc, descriptive): where on the fresh days does BRACE gain over TWAP?

  w1_where.py [R]   -> out/W1_results.json

Strata of exogenous market conditions per order (adverse price move, realised volatility); cost by stratum,
quantile profile, tail rank of BRACE + SNES against the AC grid. Two-way bootstrap (days x seeds).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

A = S.A13
SRC = S.OUT.parent / "out_k18" / "E5" / "rp_fresh"
WIN = A / "roots" / "fresh" / "results" / "replay_windows" / "rp_fresh_4096.npz"
R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(20261129)
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
QS = [0.5, 0.75, 0.9, 0.95, 0.99]
COL = "is_hs"


def load(name):
    return pd.read_parquet(SRC / f"{name}.parquet", columns=[COL, "T"])


# ------------------------------------------------------------------ market conditions per order (exogenous)
z = np.load(WIN)
day = z["meta"][:, 0].astype(int)
_, day = np.unique(day, return_inverse=True)
nd = day.max() + 1
T = load("run:twap@qrr_s0")["T"].to_numpy()
t_all, p_all, st, en = z["t"], z["p"], z["start"], z["end"]
adv, vol = np.zeros(len(st)), np.zeros(len(st))
for b in range(len(st)):
    tb, pb = t_all[st[b]:en[b]], p_all[st[b]:en[b]].astype(np.float64)
    n0 = int(np.searchsorted(tb, np.float32(20.0), side="right"))
    n1 = int(np.searchsorted(tb, np.float32(20.0) + np.float32(T[b]), side="right"))
    seg = pb[max(n0 - 1, 0):n1]
    if len(seg) == 0:
        continue
    adv[b] = -2.0 * (seg[-1] - seg[0])                     # half-spreads; > 0: price fell (bad for a seller)
    vol[b] = 2.0 * np.sqrt((np.diff(seg) ** 2).sum())
qa = np.quantile(adv, [0.2, 0.4, 0.6, 0.8])
qv = np.quantile(vol, [1 / 3, 2 / 3])
strata = {f"adverse_q{i + 1}": np.digitize(adv, qa) == i for i in range(5)}
strata.update({f"vol_t{i + 1}": np.digitize(vol, qv) == i for i in range(3)})

# ------------------------------------------------------------------ bootstrap weights (days), per-order weights
W = np.vstack([np.ones(nd), np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(R)])])
w = W[:, day]


def wq(x, q):
    o = np.argsort(x)
    c = np.cumsum(w[:, o], 1)
    idx = (c >= q * c[:, -1:]).argmax(1)
    return x[o][idx]


def stats(x):
    out = {}
    for s, m in strata.items():
        out[s] = (w[:, m] * x[m]).sum(1) / w[:, m].sum(1)
    for q in QS:
        out[f"q{int(q * 100)}"] = wq(x, q)
    out["mean"], out["cvar"] = S.wstats(x, w)
    return out


def method(runs):
    per = {r: stats(load(r)[COL].to_numpy(np.float64)) for r in runs}
    keys = next(iter(per.values())).keys()
    return {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, R, rng)["m"] for k in keys}


def summ(a):
    lo, hi = S.interval(a[1:])
    return {"est": round(float(a[0]), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "share_below_0": round(float((a[1:] < 0).mean()), 4)}


M = {"TWAP": ["run:twap@qrr_s0"], "plain BRACE": [f"run:stack@qr_s{s}" for s in range(10)],
     "BRACE + SNES": [f"run:ppo_snes@qr_s{s}" for s in range(5)], "KL-robust AC": ["run:a9_kl@qrr_s0"],
     "AC (calibrated)": ["run:ac_cal@qrr_s0"]}
M.update({f"ac:{k:g}": [f"ac:{k:g}"] for k in GRID})
V = {lab: method(r) for lab, r in M.items()}
tw = V["TWAP"]
res = {"plan": "PLAN_W1.md", "status": "post hoc, descriptive", "R": R, "n_orders": int(len(day)), "n_days": int(nd),
       "cuts": {"adverse_quintile_cuts_hs": [round(float(x), 3) for x in qa],
                "vol_tercile_cuts_hs": [round(float(x), 3) for x in qv]},
       "stratum_sizes": {s: int(m.sum()) for s, m in strata.items()},
       "stratum_mean_adverse_hs": {s: round(float(adv[m].mean()), 3) for s, m in strata.items()},
       "methods": {}}
for lab, v in V.items():
    res["methods"][lab] = {k: {"level": round(float(a[0]), 4), "minus_twap": summ(a - tw[k])} for k, a in v.items()}
ac_cvar = np.stack([V[f"ac:{k:g}"]["cvar"] for k in GRID])
res["snes_minus_min_ac_cvar"] = summ(V["BRACE + SNES"]["cvar"] - ac_cvar.min(0))
res["snes_minus_min_ac_cvar_grid_point"] = f"ac:{GRID[int(ac_cvar[:, 0].argmin())]:g}"
res["snes_minus_kl_cvar"] = summ(V["BRACE + SNES"]["cvar"] - V["KL-robust AC"]["cvar"])
res["snes_minus_kl_mean"] = summ(V["BRACE + SNES"]["mean"] - V["KL-robust AC"]["mean"])
res["plain_minus_cal_cvar"] = summ(V["plain BRACE"]["cvar"] - V["AC (calibrated)"]["cvar"])
res["plain_minus_cal_mean"] = summ(V["plain BRACE"]["mean"] - V["AC (calibrated)"]["mean"])
(S.OUT / "W1_results.json").write_text(json.dumps(res, indent=1))
for lab in ("plain BRACE", "BRACE + SNES", "KL-robust AC", "AC (calibrated)", "ac:3"):
    r = res["methods"][lab]
    print(lab, {k: (r[k]["minus_twap"]["est"], r[k]["minus_twap"]["ci95"]) for k in r})
print({k: res[k] for k in res if k.startswith(("snes_", "plain_", "cuts", "stratum_mean"))})
