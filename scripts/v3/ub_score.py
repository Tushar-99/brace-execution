"""UrgencyBench v1 (PLAN_V6_benchmark.md): scorer and reference leaderboard -> out/UB_results.json, out/UB_leaderboard.csv.

  python ub_score.py [TASK ...]     (default: every task whose primary core runs are complete)

Per task (primary setting: selling, h = 0, extrapolation rule), every run is replayed on the same three draws of 4,096
orders. Per run: mean and CVaR95 (hs), averaged over draws; a method is the average of its seeds. Intervals: day bootstrap
(10,000 resamples, seed 20261224; days resampled jointly across all runs of a draw, then averaged over draws).
Frontier regret D (Definition 1) against TWAP and the 14 AC schedules, rebuilt in every resample. Learned methods are shown
next to their speed-matched clones (levels). Tests B1-B10 (TWAP + SNES on BX, PSX, NQ-HO40, CHIX, CRYPTO; Holm).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
from a13stats import frontier_D  # noqa: E402
from brace.replay.pairing import same_draws  # noqa: E402
from brace.stats.cluster_bootstrap import day_bootstrap  # noqa: E402
from ptests import cvar95, holm  # noqa: E402
from ub_eval import BASE, KT, OVER, units  # noqa: E402
from ub_registry import TASKS, V3, run_dirs  # noqa: E402

SEED, R = 20261224, 10000
OUT_JSON = Path(os.environ.get("UB_RESULTS", V3 / "out/UB_results.json"))     # test runs write elsewhere
OUT_CSV = OUT_JSON.with_name(OUT_JSON.name.replace("results", "leaderboard").replace(".json", ".csv"))
FRONT = [BASE] + [f"{k}:{t}" for t in KT for k in ("ac", "acc")]
B_TASKS = ("BX", "PSX", "NQ-HO40", "CHIX", "CRYPTO")
LABEL = {"twap@qrr": "TWAP", "vwap@qrr": "VWAP", "pov@qrr": "POV", "ac_cal@qrr": "AC calibrated", "ow@qrr": "Obizhaeva-Wang",
         "cj@qrr": "Cartea-Jaimungal", "ac_lo_imb@qrr": "AC + passive orders (imbalance)", "mmm:3": "MMM (CVaR-optimal)",
         "stack@qr": "BRACE policy", "stack_dr@qr": "BRACE policy, day-randomised", "brace@qrr": "brace (adversarial)",
         "ppo_snes@qr": "BRACE + SNES", "snes@qr": "SNES", "es@qr": "ES", "ppo_es@qr": "PPO + ES", "ac_cem@qr": "AC + CEM",
         "ddqn_place@qr": "DDQN placement", "mopo@qrr": "MOPO", "rambo@qrr": "RAMBO",
         "w1c_ft_it150": "BRACE retrained on the IEX book", "ov_mmm_snes": "MMM + SNES", "ov_twap_snes": "TWAP + SNES"}


def reuse_dirs(task, setting, draw):
    d = run_dirs(task, setting, draw)
    if task == "IEX-25":
        d.append(V3 / ("out/V4C" if setting == "a14" else f"out/V4E/{setting}") / draw)
    elif task == "IEX-26":
        d.append(V3 / ("out/V4B" if setting == "a14" else f"out/V4E/{setting}") / draw)
    elif task == "NQ":
        d.append(V3 / f"out/V5/{setting}" / draw)
    return d


def find(task, setting, draw, name):
    for d in reuse_dirs(task, setting, draw):
        if (d / f"{name}.parquet").exists():
            return d / f"{name}.parquet"
    return None


def method_of(name):
    kind, rid = name.split(":", 1)
    if kind in ("ac", "acc", "mmm"):
        return name
    base = rid.rsplit("_s", 1)[0] if "_s" in rid else rid
    if rid.startswith("w1c_ft_"):
        base = "w1c_ft_it150"
    return base + (" clone" if kind == "cloneG" else "")


def expected(tiers=("core", "A", "B")):
    return {tier: [n for u in units(tier) for n in u] for tier in tiers}


def root_of(task):
    return Path(TASKS[task]["root"])


def load(task, setting, draw, names):
    with np.load(root_of(task) / "results/replay_windows" / f"{draw}_4096.npz") as z:
        day = z["meta"][:, 0].astype(int)
    kref = json.loads((root_of(task) / "results/prior/kappa_range.json").read_text())["k_ref"]
    ref, X = None, []
    for n in names:
        f = pd.read_parquet(find(task, setting, draw, n), columns=["is_hs", "asset", "T", "q_frac", "kappa", "policy",
                                                                   "eval_set"])
        ref = f if ref is None else ref
        assert same_draws(f, ref) and f.policy.eq(n).all() and f.eval_set.eq(draw).all(), (task, draw, n)
        assert np.isfinite(f.is_hs).all() and len(f) == len(day) == 4096 and np.allclose(f.kappa, kref, atol=1e-5, rtol=0)
        X.append(f.is_hs.to_numpy(dtype=np.float64))
    return np.stack(X), day


def frontier_vec(pm, pc, SM, SC):
    """D for many policies (pm, pc: [P]) against one frontier (SM, SC: [S]); identical to a13stats.frontier_D."""
    eff = [i for i in range(len(SM)) if not np.any((SM <= SM[i]) & (SC <= SC[i]) & ((SM < SM[i]) | (SC < SC[i])))]
    o = sorted(eff, key=lambda i: SC[i])
    xc, ym = SC[o], SM[o]
    return pm - np.interp(pc, xc, ym), pc >= xc[0]


def analyse(task, setting, names, groups):
    """names: runs; groups: method -> run indices. Returns per-method levels, D and intervals (draws averaged)."""
    draws = list(TASKS[task]["draws"])
    C, M, BC, BM, ndays = [], [], [], [], None
    for dr in draws:
        X, day = load(task, setting, dr, names)
        ndays = len(np.unique(day))
        m, c = day_bootstrap(X, day, SEED, R, device=os.environ.get("BRACE_BOOTSTRAP_DEVICE", "cpu"), batch_size=16)
        C.append(cvar95(X)); M.append(X.mean(1)); BC.append(c); BM.append(m)
    C, M, BC, BM = (np.mean(v, 0) for v in (C, M, BC, BM))
    fi = [names.index(n) for n in FRONT]
    keys = list(groups)
    gm = np.array([M[groups[k]].mean() for k in keys]); gc = np.array([C[groups[k]].mean() for k in keys])
    bgm = np.stack([BM[:, groups[k]].mean(1) for k in keys], 1); bgc = np.stack([BC[:, groups[k]].mean(1) for k in keys], 1)
    D, reach = frontier_vec(gm, gc, M[fi], C[fi])
    for j in range(len(keys)):                                    # check against the reference implementation
        d0, ok0 = frontier_D(gm[j], gc[j], M[fi], C[fi])
        assert abs(d0 - D[j]) < 1e-9 and ok0 == reach[j], (keys[j], d0, D[j])
    bD = np.empty((R, len(keys))); bReach = np.empty((R, len(keys)), bool)
    for r in range(R):
        bD[r], bReach[r] = frontier_vec(bgm[r], bgc[r], BM[r, fi], BC[r, fi])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    out = {}
    for j, k in enumerate(keys):
        out[k] = {"runs": len(groups[k]), "mean": float(gm[j]), "mean_ci95": q(bgm[:, j]), "cvar95": float(gc[j]),
                  "cvar95_ci95": q(bgc[:, j]), "D": float(D[j]), "D_ci95": q(bD[:, j]),
                  "p_D_nonneg": float((bD[:, j] >= 0).mean()), "reachable": bool(reach[j]),
                  "share_unreachable": float(1 - bReach[:, j].mean())}
    tw = keys.index("twap@qrr")
    for j, k in enumerate(keys):
        d = bgc[:, j] - bgc[:, tw]
        out[k]["p_cvar_not_below_twap"] = float((d >= 0).mean())
        ck = k + " clone"
        if ck in groups:
            dc = bgc[:, j] - bgc[:, keys.index(ck)]
            out[k]["clone_cvar95"] = out[ck]["cvar95"]
            out[k]["p_cvar_not_below_clone"] = float((dc >= 0).mean())
    best = min((k for k in keys if k.startswith(("ac:", "acc:")) or k == "twap@qrr"), key=lambda k: out[k]["cvar95"])
    return {"draws": draws, "days": ndays, "orders": 4096 * len(draws), "methods": out, "best_schedule_by_cvar": best}


def beyond(task, setting, names):
    n = b = 0
    for dr in TASKS[task]["draws"]:
        for nm in names:
            for d in reuse_dirs(task, setting, dr):
                p = d / f"{nm}.counts.json"
                if p.exists():
                    c = json.loads(p.read_text())
                    n, b = n + c["orders"], b + c["beyond_record"]
                    break
    return b / n if n else None


def score(task):
    exp = expected()
    res = {"task": task, "venue": TASKS[task]["venue"], "assets": len(TASKS[task]["assets"]), "overlap": TASKS[task]["overlap"],
           "completion": {}}
    have = {}
    for tier, names in exp.items():
        ok = [n for n in names if all(find(task, "a14", dr, n) for dr in TASKS[task]["draws"])]
        res["completion"][tier] = [len(ok), len(names)]
        have[tier] = len(ok) == len(names)
    if not have["core"]:
        return res
    names = exp["core"] + (exp["A"] if have["A"] else []) + (exp["B"] if have["B"] else [])
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(method_of(n), []).append(i)
    res["primary"] = analyse(task, "a14", names, groups)
    res["beyond_record_share"] = {"TWAP": beyond(task, "a14", [BASE]), "TWAP + SNES": beyond(task, "a14", OVER)}
    res["stress"] = {}
    for st in ("flat", "h60", "buy"):
        if all(find(task, st, dr, n) for dr in TASKS[task]["draws"] for n in exp["core"]):
            g = {}
            for i, n in enumerate(exp["core"]):
                g.setdefault(method_of(n), []).append(i)
            res["stress"][st] = analyse(task, st, exp["core"], g)
    return res


if __name__ == "__main__":
    tasks = sys.argv[1:] or list(TASKS)
    res = {"plan": "PLAN_V6_benchmark.md (+ amendments 1-7)", "seed": SEED, "resamples": R, "tasks": {}}
    prev = OUT_JSON
    if prev.exists() and sys.argv[1:]:
        res["tasks"] = json.loads(prev.read_text()).get("tasks", {})
    for t in tasks:
        res["tasks"][t] = score(t)
        print(t, json.dumps(res["tasks"][t]["completion"]), flush=True)
    tests = {}
    for i, t in enumerate(B_TASKS):
        r = res["tasks"].get(t, {}).get("primary")
        if r is None:
            continue
        o = r["methods"]["ov_twap_snes"]
        tests[f"B{2 * i + 1}"] = {"task": t, "claim": "TWAP + SNES: frontier regret D < 0", "D": o["D"], "ci95": o["D_ci95"],
                                  "p_one_sided": o["p_D_nonneg"]}
        tests[f"B{2 * i + 2}"] = {"task": t, "claim": "TWAP + SNES: CVaR95 below TWAP", "policy_cvar": o["cvar95"],
                                  "comparator_cvar": r["methods"]["twap@qrr"]["cvar95"],
                                  "p_one_sided": o["p_cvar_not_below_twap"]}
    if tests:
        holm(tests)
    res["tests_B"] = tests
    OUT_JSON.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    rows = []
    for t, r in res["tasks"].items():
        for k, v in r.get("primary", {}).get("methods", {}).items():
            rows.append({"task": t, "method": k, "label": LABEL.get(k.replace(" clone", ""), k) + (" (clone)" if k.endswith(" clone") else ""),
                         **{c: v.get(c) for c in ("runs", "mean", "cvar95", "D", "clone_cvar95")},
                         "D_lo": v["D_ci95"][0], "D_hi": v["D_ci95"][1]})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(json.dumps(tests, indent=1))
