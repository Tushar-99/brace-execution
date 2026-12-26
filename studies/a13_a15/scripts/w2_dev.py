"""W2 stage 1 (PLAN_W2.md): 11-set development averages of every candidate and control; mechanical selection.

  w2_dev.py   -> out/W2_dev_results.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

A = S.A13
W2 = S.OUT / "W2"
E1 = S.OUT / "E1"
EP = Path("/wd/users/s24124/BRACE_v2/full_implementation/results/episodes")
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def x(path):
    return pd.read_parquet(path, columns=["is_hs"])["is_hs"].to_numpy(np.float64)


def mc(v):
    m, c = S.wstats(v, np.ones((1, len(v))))
    return float(m[0]), float(c[0])


def set_stats(files_per_component):
    """files_per_component: list of paths (one per component set of an 11-set entry) -> (mean, cvar) pooled."""
    v = np.concatenate([x(p) for p in files_per_component])
    return mc(v)


def avg_over_sets(name_fn):
    """name_fn(component_set) -> path; returns 11-set average (mean, cvar) and per-set values."""
    per = {}
    for lab, comps in S.SETS:
        paths = [name_fn(c) for c in comps]
        if not all(p.exists() for p in paths):
            return None, None
        per[lab] = set_stats(paths)
    return (float(np.mean([v[0] for v in per.values()])), float(np.mean([v[1] for v in per.values()]))), per


res = {"plan": "PLAN_W2.md", "stage": "selection on development data", "methods": {}}


def add(label, seeds_fn):
    vals = []
    per_seed = {}
    for s, fn in seeds_fn:
        a, per = avg_over_sets(fn)
        if a is None:
            res["methods"][label] = {"missing": True}
            return
        vals.append(a)
        per_seed[s] = {"mean": a[0], "cvar": a[1], "per_set": per}
    res["methods"][label] = {"mean": float(np.mean([v[0] for v in vals])), "cvar": float(np.mean([v[1] for v in vals])),
                             "per_seed": per_seed}


add("TWAP", [("s0", lambda c: W2 / c / "run:twap@qrr_s0.parquet")])
for k in GRID:
    add(f"ac:{k:g}", [("-", lambda c, k=k: E1 / c / f"ac:{k:g}.parquet")])
add("plain BRACE (stack@qr, 10 seeds)", [(f"s{s}", lambda c, s=s: EP / c / f"stack@qr_s{s}.parquet") for s in range(10)])
add("plain BRACE (stack@qr, seeds 0-4)", [(f"s{s}", lambda c, s=s: EP / c / f"stack@qr_s{s}.parquet") for s in range(5)])
add("BRACE + SNES", [(f"s{s}", lambda c, s=s: EP / c / f"ppo_snes@qr_s{s}.parquet") for s in range(5)])
CAND = []
for rid in ("ppo_snes@qr", "stack@qr"):
    for th in (2, 4, 6):
        lab = f"trig:{rid}:{th}"
        CAND.append(lab)
        add(lab, [(f"s{s}", lambda c, s=s, rid=rid, th=th: W2 / c / f"trig:{rid}_s{s}:{th}.parquet") for s in range(5)])
# PLAN_W2_amend1.md: added candidates
for th in (2, 4, 6):
    lab = f"trigaim:ppo_snes@qr:{th}"
    CAND.append(lab)
    add(lab, [(f"s{s}", lambda c, s=s, th=th: W2 / c / f"trigaim:ppo_snes@qr_s{s}:{th}.parquet") for s in range(5)])
for tau in ("0.2", "0.5"):
    lab = f"imbg:ppo_snes@qr:{tau}"
    CAND.append(lab)
    add(lab, [(f"s{s}", lambda c, s=s, tau=tau: W2 / c / f"imbg:ppo_snes@qr_s{s}:{tau}.parquet") for s in range(5)])
for rid in ("ppo_snes@qr", "stack@qr"):
    lab = f"lim:{rid}:1.5"
    CAND.append(lab)
    add(lab, [(f"s{s}", lambda c, s=s, rid=rid: W2 / c / f"lim:{rid}_s{s}:1.5.parquet") for s in range(5)])
    lab = f"kappa_hi:{rid}"
    CAND.append(lab)
    add(lab, [(f"s{s}", lambda c, s=s, rid=rid: S.OUT / "W2K" / c / f"run:{rid}_s{s}.parquet") for s in range(5)])
# classical controls and strong baselines (not eligible)
for kT in (3, 6):
    for th in (2, 4, 6):
        add(f"trigac:{kT}:{th}", [("-", lambda c, kT=kT, th=th: W2 / c / f"trigac:{kT}:{th}.parquet")])
        add(f"trigacaim:{kT}:{th}", [("-", lambda c, kT=kT, th=th: W2 / c / f"trigacaim:{kT}:{th}.parquet")])
for tau in ("0.2", "0.5"):
    add(f"imbtw:{tau}", [("-", lambda c, tau=tau: W2 / c / f"imbtw:{tau}.parquet")])
for kT in (1, 2, 3, 4, 6, 8):                                   # PLAN_W2_amend2.md: MMM dynamic CVaR and static exp
    add(f"mmm:{kT}", [("-", lambda c, kT=kT: W2 / c / f"mmm:{kT}.parquet")])
    add(f"mmmexp:{kT}", [("-", lambda c, kT=kT: W2 / c / f"mmmexp:{kT}.parquet")])
for n, lab in (("run:a9_kl@qrr_s0", "KL-robust AC"), ("run:ac_cal@qrr_s0", "AC (calibrated)")):
    add(lab, [("-", lambda c, n=n: E1 / c / f"{n}.parquet")])
for k in GRID:
    add(f"acc:{k:g}", [("-", lambda c, k=k: E1 / c / f"acc:{k:g}.parquet")])

M = res["methods"]
tw = M["TWAP"]
# frontier regret against the 11-set-average AC grid (descriptive)
pts = sorted((M[f"ac:{k:g}"]["cvar"], M[f"ac:{k:g}"]["mean"]) for k in GRID if not M[f"ac:{k:g}"].get("missing"))
eff, best = [], np.inf
for c, m in pts:                       # efficient points: increasing cvar, strictly decreasing mean
    if m < best:
        eff.append((c, m)); best = m
eff = sorted(eff)
for lab, v in M.items():
    if v.get("missing") or lab.startswith(("ac:", "acc:")):
        continue
    cs, ms = np.array([e[0] for e in eff]), np.array([e[1] for e in eff])
    c = v["cvar"]
    fm = float(ms[0]) if c <= cs[0] else (float(ms[-1]) if c >= cs[-1] else float(np.interp(c, cs, ms)))
    v["D_vs_ac_grid"] = v["mean"] - fm
    v["reachable"] = bool(c >= cs[0])
    v["mean_minus_twap"] = v["mean"] - tw["mean"]
    v["cvar_minus_twap"] = v["cvar"] - tw["cvar"]

res["missing"] = [k for k, v in M.items() if v.get("missing")]
res["candidates"] = CAND
incomplete = [c for c in CAND if M[c].get("missing")]
elig = [c for c in CAND if not M[c].get("missing") and M[c]["cvar"] < tw["cvar"]]
res["eligible"] = elig
res["selected"] = (None if incomplete else (min(elig, key=lambda c: (M[c]["mean"], M[c]["cvar"])) if elig else None))
res["incomplete_candidates"] = incomplete
(S.OUT / "W2_dev_results.json").write_text(json.dumps(res, indent=1))
print(f"{'method':38s} {'mean':>7s} {'CVaR':>7s} {'d mean':>7s} {'d CVaR':>7s} {'D':>6s}")
for lab, v in M.items():
    if v.get("missing"):
        print(f"{lab:38s} missing")
        continue
    if lab.startswith(("ac:", "acc:")):
        continue
    print(f"{lab:38s} {v['mean']:7.3f} {v['cvar']:7.3f} {v['mean_minus_twap']:+7.3f} {v['cvar_minus_twap']:+7.3f} "
          f"{v['D_vs_ac_grid']:+6.3f}{'' if v['reachable'] else ' (nr)'}")
print("eligible:", elig)
print("incomplete candidates:", incomplete)
print("SELECTED:", res["selected"])
