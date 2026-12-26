"""POST HOC (decided after the U25 levels were seen): the paper's pre-specified fresh-day contrasts C1 and C2 (plan A13)
and the BRACE + SNES tail contrast, applied unchanged to the untouched 2025 IEX days (U25), selling and buying.

  u25_replicate.py [R]   -> out/U25_replicate_results.json

C1: CVaR95(plain BRACE, 10 seeds) - CVaR95(TWAP) < 0.  C2: D(plain BRACE) < 0 against the 12-point AC grid.
Also: BRACE + SNES (5 seeds) minus TWAP (CVaR95, mean), D of BRACE + SNES, and both against the continuous-order AC
grid and MMM's dynamic and static families (lowest mean at the policy's tail). Days x seeds bootstrap.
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
rng = np.random.default_rng(20261130)
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def summ(a):
    lo, hi = S.interval(a[1:])
    return {"est": round(float(a[0]), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_one_sided": round(float((a[1:] >= 0).mean()), 4)}


res = {"status": "post hoc", "R": R, "sides": {}}
for side in ("rp_u25", "rp_u25_buy"):
    day = np.load(A / f"roots/u25/results/replay_windows/{side}_4096.npz")["meta"][:, 0].astype(int)
    _, day = np.unique(day, return_inverse=True)
    nd = day.max() + 1
    rw = np.random.default_rng(20261130 + (1 if side.endswith("buy") else 0))
    W = np.vstack([np.ones(nd), np.stack([np.bincount(rw.integers(0, nd, nd), minlength=nd) for _ in range(R)])])
    w = W[:, day]

    def st(name):
        x = pd.read_parquet(A / "out/W2U" / side / f"{name}.parquet", columns=["is_hs"]).is_hs.to_numpy(np.float64)
        m, c = S.wstats(x, w)
        return {"mean": m, "cvar": c}

    def method(names):
        per = {n: st(n) for n in names}
        return {k: S.seed_combine({n: per[n][k] for n in names}, {"m": names}, R, rng)["m"] for k in ("mean", "cvar")}

    tw = st("run:twap@qrr_s0")
    plain = method([f"run:stack@qr_s{k}" for k in range(10)])
    snes = method([f"run:ppo_snes@qr_s{k}" for k in range(5)])
    grid = {f"ac:{k:g}": tuple(st(f"ac:{k:g}")[x] for x in ("mean", "cvar")) for k in GRID}
    acc = {f"acc:{k:g}": tuple(st(f"acc:{k:g}")[x] for x in ("mean", "cvar")) for k in GRID}
    mmm = {f"mmm:{k}": tuple(st(f"mmm:{k}")[x] for x in ("mean", "cvar")) for k in (1, 2, 3, 4, 6, 8)}
    mexp = {f"mmmexp:{k}": tuple(st(f"mmmexp:{k}")[x] for x in ("mean", "cvar")) for k in (1, 2, 3, 4, 6, 8)}
    o = {"n_days": int(nd)}
    for lab, M in (("plain BRACE", plain), ("BRACE + SNES", snes)):
        e = {"mean": round(float(M["mean"][0]), 4), "cvar": round(float(M["cvar"][0]), 4),
             "cvar_minus_twap": summ(M["cvar"] - tw["cvar"]), "mean_minus_twap": summ(M["mean"] - tw["mean"])}
        for fl, F in (("ac_grid", grid), ("continuous_ac", acc), ("mmm_dynamic", mmm), ("mmm_static", mexp)):
            D, reach = d_dist(M["mean"], M["cvar"], F)
            e[f"D_{fl}"] = summ(D); e[f"D_{fl}_reachable"] = bool(reach[0])
        o[lab] = e
    o["TWAP"] = {"mean": round(float(tw["mean"][0]), 4), "cvar": round(float(tw["cvar"][0]), 4)}
    res["sides"][side] = o
(S.OUT / "U25_replicate_results.json").write_text(json.dumps(res, indent=1))
for side, o in res["sides"].items():
    print(f"== {side}: TWAP {o['TWAP']}")
    for lab in ("plain BRACE", "BRACE + SNES"):
        e = o[lab]
        print(f"  {lab:13s} mean {e['mean']} cvar {e['cvar']} | C1 cvar-TWAP {e['cvar_minus_twap']} | mean-TWAP {e['mean_minus_twap']}")
        for fl in ("ac_grid", "continuous_ac", "mmm_dynamic", "mmm_static"):
            print(f"      D vs {fl:14s} {e['D_' + fl]} reachable={e['D_' + fl + '_reachable']}")
