"""v4d (PLAN_V4d_stress.md): gates G-path and G-mirror, tests P1-P6 (2025 days; seed 20261222, Holm over six) and
levels of every setting -> out/V4E_results.json."""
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

U25, FRESH = ("rp_u25", "rp_u25b", "rp_u25c"), ("rp_fresh", "rp_fresh2", "rp_fresh3", "rp_fresh4")
SEED, R = 20261222, 10000
RUNS = {"flat": U25 + FRESH, "thin": U25, "thick": U25, "h10": U25, "h60": U25, "hinf": U25, "buy": U25 + FRESH}
PRIMARY = {"P1": ("flat", "D"), "P2": ("flat", "twap"), "P3": ("h60", "D"), "P4": ("h60", "twap"),
           "P5": ("buy", "D"), "P6": ("buy", "twap")}


def root_of(draw):
    return V3 / ("roots/u25_v3" if draw.startswith("rp_u25") else "roots/fresh_v3")


def ref_dir(draw):
    return V3 / ("out/V4C" if draw.startswith("rp_u25") else "out/V4B") / draw


def load_raw(setting, draw):
    root, d = root_of(draw), V3 / "out/V4E" / setting / draw
    kref = json.loads((root / "results/prior/kappa_range.json").read_text())["k_ref"]
    with np.load(root / "results/replay_windows" / f"{draw}_4096.npz") as z:
        day = z["meta"][:, 0].astype(int)
    ref, X = None, []
    for n in NAMES:
        f = pd.read_parquet(d / f"{n}.parquet", columns=["is_hs", "asset", "T", "q_frac", "kappa", "policy", "eval_set",
                                                         "setting"])
        ref = f if ref is None else ref
        assert same_draws(f, ref) and f.policy.eq(n).all() and f.eval_set.eq(draw).all() and f.setting.eq(setting).all()
        assert np.isfinite(f.is_hs).all() and len(f) == len(day) == 4096 and np.allclose(f.kappa, kref, atol=1e-5, rtol=0)
        X.append(f.is_hs.to_numpy(dtype=np.float64))
    if setting == "buy":                                  # the orders (asset, T, q) are those of the selling draw
        s = pd.read_parquet(ref_dir(draw) / f"{NAMES[0]}.parquet", columns=["asset", "T", "q_frac", "kappa"])
        assert same_draws(ref, s), "buy orders differ from the selling orders"
    return np.stack(X), day


def gate_path(setting, draw):
    """Amendments 1-2: open-loop policies (TWAP, AC grid) keep their h = 0 paths up to float32 rounding (gated, <= 1e-4);
    for the overlays and their clones the share of orders whose path differs from h = 0 is reported."""
    worst, changed = 0.0, {}
    for n in NAMES:
        a = np.stack(pd.read_parquet(V3 / "out/V4E" / setting / draw / f"{n}.parquet", columns=["hold"]).hold.values)
        b = np.stack(pd.read_parquet(ref_dir(draw) / f"{n}.parquet", columns=["hold"]).hold.values)
        assert a.shape == b.shape
        d = np.abs(a - b).max(1)
        if n == NAMES[0] or n in AC:
            worst = max(worst, float(d.max()))
        else:
            changed[n] = float((d > 1e-3).mean())
    return {"open_loop_max_abs": worst, "closed_loop_share_changed": changed}


def analyse(setting, draws):
    C, M, BC, BM, days = [], [], [], [], None
    for s in draws:
        X, day = load(setting, s)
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
        f, j = "both", FR["both"]
        pm, pc, bm, bc = M[ix[who]].mean(), C[ix[who]].mean(), BM[:, ix[who]].mean(1), BC[:, ix[who]].mean(1)
        d, ok = frontier_D(pm, pc, M[j], C[j])
        b = np.array([frontier_D(bm[r], bc[r], BM[r, j], BC[r, j]) for r in range(R)])
        D[who] = {"D": float(d), "mean": float(pm), "frontier_mean": float(pm - d), "cvar95": float(pc),
                  "reachable": bool(ok), "ci95": q(b[:, 0]), "p_one_sided": float((b[:, 0] >= 0).mean()),
                  "share_unreachable": float(1 - b[:, 1].mean())}
    cmp = {}
    for k, lab in (("twap", "TWAP"), ("clone", "speed-matched clones")):
        d = BC[:, o].mean(1) - BC[:, ix[k]].mean(1)
        cmp[k] = {"policy_cvar": float(C[o].mean()), "comparator_cvar": float(C[ix[k]].mean()), "comparator": lab,
                  "diff": float(C[o].mean() - C[ix[k]].mean()), "ci95": q(d), "p_one_sided": float((d >= 0).mean())}
    groups = {"TWAP": ix["twap"], "TWAP + SNES": o, "speed-matched clones": ix["clone"], **{n: [NAMES.index(n)] for n in AC}}
    lev = {g: {"runs": len(C[i]), "mean": float(M[i].mean()), "mean_ci95": q(BM[:, i].mean(1)), "cvar95": float(C[i].mean()),
               "cvar95_ci95": q(BC[:, i].mean(1))} for g, i in groups.items()}
    sched = ix["sched"]
    best = int(np.argmin(C[sched]))
    dm = BM[:, o].mean(1) - BM[:, 0]
    X0, _ = load(setting, draws[0])
    act = [i for i in range(10) if not np.array_equal(X0[1 + i], X0[0])]     # seeds whose policy differs from TWAP
    return {"draws": list(draws), "days": len(days), "orders": 4096 * len(draws), "frontier": D, "vs": cmp, "levels": lev,
            "best_schedule_by_cvar": {"name": NAMES[sched[best]], "cvar95": float(C[sched][best]),
                                      "mean": float(M[sched][best])},
            "mean_vs_twap": {"diff": float(M[o].mean() - M[0]), "ci95": q(dm), "p_one_sided": float((dm >= 0).mean())},
            "corrected_seeds_first_draw": act,
            "per_seed_cvar95": C[o].tolist(), "per_seed_mean": M[o].tolist()}


_cache = {}


def load(setting, draw):
    if (setting, draw) not in _cache:
        _cache[(setting, draw)] = load_raw(setting, draw)
    return _cache[(setting, draw)]


def counts(setting, draws):
    out = {}
    for g, names in (("TWAP", [NAMES[0]]), ("TWAP + SNES", NAMES[1:11])):
        o = b = n = 0
        for s in draws:
            for nm in names:
                c = json.loads((V3 / "out/V4E" / setting / s / f"{nm}.counts.json").read_text())
                n, o, b = n + c["orders"], o + c["beyond_visible"], b + c["beyond_record"]
        out[g] = {"market_orders": n, "beyond_visible_share": o / max(n, 1), "beyond_record_share": b / max(n, 1)}
    return out


if __name__ == "__main__":
    gates = {"G_path": {}, "G_mirror": {}}
    for st in ("flat", "thin", "thick"):
        for s in RUNS[st]:
            gates["G_path"][f"{st}/{s}"] = gate_path(st, s)
    for s in RUNS["buy"]:
        deep = V3 / ("roots/u25_deep" if s.startswith("rp_u25") else "roots/fresh_deep")
        gates["G_mirror"][s] = json.loads((deep / f"deepwin_{s}_mbuy_4096.json").read_text())
    gates["G_path_pass"] = all(v["open_loop_max_abs"] <= 1e-4 for v in gates["G_path"].values())
    gates["G_mirror_pass"] = all(v["pass"] for v in gates["G_mirror"].values())
    print(json.dumps({"G_path_pass": gates["G_path_pass"], "G_mirror_pass": gates["G_mirror_pass"],
                      "open_loop_max_abs": max(v["open_loop_max_abs"] for v in gates["G_path"].values())}), flush=True)
    res = {"plan": "PLAN_V4d_stress.md", "seed": SEED, "resamples": R, "gates": gates}
    if not (gates["G_path_pass"] and gates["G_mirror_pass"]):
        (V3 / "out/V4E_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
        sys.exit("gate failed: no tests computed")
    res["settings"] = {}
    for st, dr in RUNS.items():
        r = {"u25": analyse(st, U25)}
        r["u25"]["beyond_counts"] = counts(st, U25)
        if any(s in dr for s in FRESH):
            r["fresh"] = analyse(st, FRESH)
            r["fresh"]["beyond_counts"] = counts(st, FRESH)
        r["per_draw"] = {s: analyse(st, (s,)) for s in dr}
        res["settings"][st] = r
        print(st, json.dumps({"D": r["u25"]["frontier"]["over"]["D"], "twap": r["u25"]["vs"]["twap"]}), flush=True)
    tests = {}
    for t, (st, kind) in PRIMARY.items():
        u = res["settings"][st]["u25"]
        tests[t] = dict(u["frontier"]["over"] if kind == "D" else u["vs"]["twap"], setting=st,
                        claim="frontier regret D < 0 (15 schedules)" if kind == "D" else "CVaR95 below TWAP")
    holm(tests)
    res["tests"] = tests
    (V3 / "out/V4E_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(tests, indent=1))
