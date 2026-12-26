"""A13 analyses (PLAN.md). python analyze.py e1|e2|e3|e4|e5|e6  -> out/<EXP>_results.json (+ printed summary)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
FOCUS = {"stack@qr": 10, "ppo_snes@qr": 5, "brace@qrr": 5}
STD14 = [f"{m}@qrr" for m in S.STANDARD]
rng = np.random.default_rng(20261128)


def fmt(x):
    return float(np.round(x, 4))


def study_file(comp, run):
    return S.STUDY_EP / comp / f"{run}.parquet"


def a13_file(exp, comp, name, sub=""):
    return S.OUT / exp / comp / sub / f"{name}.parquet" if sub else S.OUT / exp / comp / f"{name}.parquet"


def set_avg(RB, files_by_comp, per_stock=False):
    """files_by_comp(comp) -> path; returns {stat: [R+1]} 11-set average and per-set dict."""
    per = {}
    for name, comps in S.SETS:
        per[name] = RB.run_stats(comps, [files_by_comp(c) for c in comps], per_stock)
    avg = {k: np.mean([per[n][k] for n, _ in S.SETS], 0) for k in per[S.SETS[0][0]]}
    return avg, per


def seed_runs(method):
    return sorted(p.stem for p in (S.STUDY_EP / "rp_test").glob(f"{method}_s*.parquet"))


def method_boot(RB, method, per_stock=False, source=None):
    """Seed-resampled method value: 11-set average and per set, from the study's (or another) episode files."""
    runs = seed_runs(method) if source is None else source[0]
    avgs, pers = {}, {}
    for r in runs:
        f = (lambda c, r=r: study_file(c, r)) if source is None else (lambda c, r=r: source[1](c, r))
        avgs[r], pers[r] = set_avg(RB, f, per_stock)
    out = {}
    for k in avgs[runs[0]]:
        out[k] = S.seed_combine({r: avgs[r][k] for r in runs}, {"m": runs}, RB.R, rng)["m"]
    per_set = {n: {k: S.seed_combine({r: pers[r][n][k] for r in runs}, {"m": runs}, RB.R, rng)["m"]
                   for k in pers[runs[0]][n]} for n, _ in S.SETS}
    return out, per_set, {r: avgs[r] for r in runs}


def d_dist(pm, pc, sched):
    """Risk-matched D per replicate against schedule dict {name: (mean[R+1], cvar[R+1])}."""
    names = list(sched)
    M = np.stack([sched[n][0] for n in names])
    C = np.stack([sched[n][1] for n in names])
    D, reach = np.empty(len(pm)), np.empty(len(pm), bool)
    for r in range(len(pm)):
        D[r], reach[r] = S.frontier_D(pm[r], pc[r], M[:, r], C[:, r])
    return D, reach


# ----------------------------------------------------------------------------------------------- E1
def e1():
    res = {}
    for col in ("is_hs", "is_bps"):
        RB = S.ReplayBoot(R=4000, col=col)
        fam = {"AC-MO": [f"ac:{k}" for k in GRID], "AC-passive": [f"aclo:{k}" for k in GRID],
               "AC-cont": [f"acc:{k}" for k in GRID], "cTWAP": [f"ctwap:{k}" for k in range(4, 11)]}
        sched, per_set_sched = {}, {}
        for f, names in fam.items():
            for n in names:
                avg, per = set_avg(RB, lambda c, n=n: a13_file("E1", c, n))
                sched[n] = (avg["mean"], avg["cvar"])
                per_set_sched[n] = per
        for m in STD14:
            avg, per = set_avg(RB, lambda c, m=m: study_file(c, f"{m}_s0"))
            sched[m] = (avg["mean"], avg["cvar"])
            per_set_sched[m] = per
        out = {"schedules_11set": {n: {"mean": fmt(v[0][0]), "cvar": fmt(v[1][0])} for n, v in sched.items()}}
        F_AC = {n: sched[n] for n in fam["AC-MO"]}
        F_S = dict(sched)
        for m in FOCUS:
            mb, per_set, runs = method_boot(RB, m)
            row = {"mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0])}
            for fname, Fr in (("F_AC", F_AC), ("F_S", F_S)):
                D, reach = d_dist(mb["mean"], mb["cvar"], Fr)
                row[fname] = {"D_point": fmt(D[0]), "reachable_point": bool(reach[0]), "D_ci95": S.interval(D[1:]),
                              "share_D_above0": fmt((D[1:] > 0).mean()), "share_not_reachable": fmt((~reach[1:]).mean())}
                # dominance by a single frontier point (point estimate)
                dom = [n for n in Fr if Fr[n][0][0] <= mb["mean"][0] and Fr[n][1][0] <= mb["cvar"][0]]
                row[fname]["dominated_by"] = dom
                # per run (no bootstrap): D of every seed
                row[fname]["D_per_seed"] = {r: fmt(S.frontier_D(a["mean"][0], a["cvar"][0],
                                                                  np.array([Fr[n][0][0] for n in Fr]),
                                                                  np.array([Fr[n][1][0] for n in Fr]))[0]) for r, a in runs.items()}
                # per set (point): D and dominance counts
                ps = {}
                for name, _ in S.SETS:
                    sm = np.array([per_set_sched[n][name]["mean"][0] for n in Fr])
                    sc = np.array([per_set_sched[n][name]["cvar"][0] for n in Fr])
                    pm, pc = per_set[name]["mean"][0], per_set[name]["cvar"][0]
                    d, rch = S.frontier_D(pm, pc, sm, sc)
                    ps[name] = {"D": fmt(d), "reachable": bool(rch), "dominated": bool(np.any((sm <= pm) & (sc <= pc)))}
                row[fname]["per_set"] = ps
                row[fname]["sets_D_above0"] = sum(v["D"] > 0 for v in ps.values())
                row[fname]["sets_dominated"] = sum(v["dominated"] for v in ps.values())
            out[m] = row
            print(col, m, json.dumps({k: row[k] for k in ("mean", "cvar")}),
                  {f: {k: row[f][k] for k in ("D_point", "D_ci95", "share_D_above0", "share_not_reachable",
                                              "sets_D_above0", "sets_dominated")} for f in ("F_AC", "F_S")}, flush=True)
        res[col] = out
    (S.OUT / "E1_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- E2
def fit_kT(path):
    """Least-squares AC urgency for a mean holdings path x_1..x_N (normalised time k/N)."""
    N = len(path)
    t = np.arange(1, N + 1) / N
    grid = np.concatenate([np.linspace(0.001, 2, 400), np.linspace(2, 60, 1200)])
    def x_of(k):
        return np.sinh(k * (1 - t)) / np.sinh(k)
    err = [np.sum((x_of(k) - path) ** 2) for k in grid]
    return float(grid[int(np.argmin(err))]), float(np.min(err))


def e2():
    res = {}
    RB = S.ReplayBoot(R=2000, col="is_hs")
    tw, _ = set_avg(RB, lambda c: study_file(c, "twap@qrr_s0"))
    for m in ("stack@qr", "ppo_snes@qr", "brace@qrr", "stack@qrr"):
        rows = {}
        for r in seed_runs(m):
            pol, _ = set_avg(RB, lambda c, r=r: a13_file("E2", c, f"run:{r}"))
            row = {"policy": {"mean": fmt(pol["mean"][0]), "cvar": fmt(pol["cvar"][0])}}
            for k in ("cloneG", "cloneA"):
                try:
                    cl, _ = set_avg(RB, lambda c, r=r, k=k: a13_file("E2", c, f"{k}:{r}"))
                except Exception as e:                      # noqa: BLE001
                    row[k] = f"missing: {e}"
                    continue
                d_m, d_c = pol["mean"] - cl["mean"], pol["cvar"] - cl["cvar"]
                share = (tw["cvar"][0] - cl["cvar"][0]) / (tw["cvar"][0] - pol["cvar"][0])
                row[k] = {"mean": fmt(cl["mean"][0]), "cvar": fmt(cl["cvar"][0]), "policy_minus_clone_mean": fmt(d_m[0]),
                          "policy_minus_clone_mean_ci_days": S.interval(d_m[1:]),
                          "policy_minus_clone_cvar": fmt(d_c[0]), "policy_minus_clone_cvar_ci_days": S.interval(d_c[1:]),
                          "share_of_tail_reduction_vs_twap_reproduced": fmt(share)}
            # holdings path and kT_eff (pooled over the 12 component sets)
            H = []
            for _, comps in S.SETS:
                for c in comps:
                    d = pd.read_parquet(a13_file("E2", c, f"run:{r}"), columns=["hold", "child", "n_mo", "n_lim"])
                    H.append(np.stack(d["hold"].values))
            H = np.concatenate(H)
            path = H.mean(0)
            kT, err = fit_kT(path)
            row["mean_holdings_path"] = [fmt(v) for v in path]
            row["forced_final_fraction"] = fmt(path[-1])
            row["kT_eff"] = fmt(kT)
            row["kT_fit_sse"] = fmt(err)
            rows[r] = row
        agg = {"n_runs": len(rows)}
        for k in ("cloneG", "cloneA"):
            vals = [v[k] for v in rows.values() if isinstance(v.get(k), dict)]
            if vals:
                agg[k] = {f: [fmt(np.min([v[f] for v in vals])), fmt(np.mean([v[f] for v in vals])),
                              fmt(np.max([v[f] for v in vals]))]
                          for f in ("policy_minus_clone_mean", "policy_minus_clone_cvar",
                                    "share_of_tail_reduction_vs_twap_reproduced")}
        agg["kT_eff_min_mean_max"] = [fmt(np.min([v["kT_eff"] for v in rows.values()])),
                                      fmt(np.mean([v["kT_eff"] for v in rows.values()])),
                                      fmt(np.max([v["kT_eff"] for v in rows.values()]))]
        agg["forced_final_fraction_mean"] = fmt(np.mean([v["forced_final_fraction"] for v in rows.values()]))
        res[m] = {"aggregate": agg, "runs": rows}
        print(m, json.dumps(agg), flush=True)
    # schedules and the collapsed recurrent-PPO policies: holdings and kT_eff
    for r in ("twap@qrr_s0", "ac_cal@qrr_s0", "a9_kl@qrr_s0", "ppo_dr@qrr_s0", "ppo_mv@qrr_s0", "mopo@qrr_s0"):
        H, C = [], []
        for _, comps in S.SETS:
            for c in comps:
                d = pd.read_parquet(a13_file("E2", c, f"run:{r}"), columns=["hold", "child"])
                H.append(np.stack(d["hold"].values))
                C.append(np.stack(d["child"].values))
        H, C = np.concatenate(H), np.concatenate(C)
        res[r] = {"mean_holdings_path": [fmt(v) for v in H.mean(0)], "kT_eff": fmt(fit_kT(H.mean(0))[0]),
                  "mean_child_fraction_per_step": [fmt(v) for v in C.mean(0)],
                  "distinct_child_patterns": int(len(np.unique(np.round(C, 3), axis=0)))}
        print(r, res[r]["kT_eff"], res[r]["mean_holdings_path"][:4], flush=True)
    (S.OUT / "E2_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- E4
def e4():
    res = {}
    names_s = ["run:twap@qrr_s0", "run:ac_cal@qrr_s0", "run:a9_kl@qrr_s0"] + [f"ac:{k}" for k in (0.01, 1, 2, 4, 8, 32)] \
        + [f"ctwap:{k}" for k in (4, 6, 8)]
    RB = S.ReplayBoot(R=2000, col="is_hs")
    for h in ("0", "60", "inf"):
        sub = f"h{h}"
        out = {"schedules": {}, "methods": {}}
        sched = {}
        for n in names_s:
            avg, _ = set_avg(RB, lambda c, n=n: a13_file("E4", c, n, sub))
            sched[n] = (avg["mean"], avg["cvar"])
            out["schedules"][n] = {"mean": fmt(avg["mean"][0]), "cvar": fmt(avg["cvar"][0])}
        F_AC = {n: sched[n] for n in names_s if n.startswith("ac:")}
        for m in FOCUS:
            runs = seed_runs(m)
            mb, _, _ = method_boot(RB, m, source=(runs, lambda c, r, sub=sub: a13_file("E4", c, f"run:{r}", sub)))
            D, reach = d_dist(mb["mean"], mb["cvar"], F_AC)
            tw = sched["run:twap@qrr_s0"]
            out["methods"][m] = {"mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0]),
                                 "cvar_minus_twap": fmt(mb["cvar"][0] - tw[1][0]),
                                 "cvar_rel_twap_pct": fmt(100 * (mb["cvar"][0] / tw[1][0] - 1)),
                                 "mean_minus_twap": fmt(mb["mean"][0] - tw[0][0]),
                                 "D_vs_F_AC": fmt(D[0]), "D_ci95": S.interval(D[1:]), "share_not_reachable": fmt((~reach[1:]).mean())}
        deep = {}
        for _, comps in S.SETS:
            for c in comps:
                for p in (S.OUT / "E4" / c / sub).glob("deep_*.json"):
                    for n, v in json.load(open(p)).items():
                        a = deep.setdefault(n, [0, 0])
                        a[0] += v["orders"]
                        a[1] += v["beyond_visible"]
        out["share_of_market_orders_beyond_visible_book"] = {n: fmt(b / max(a, 1)) for n, (a, b) in deep.items()
                                                             if not n.startswith("run:stack") or n.endswith("_s0")}
        res[sub] = out
        print(sub, json.dumps(out["methods"]), flush=True)
    # rank agreement of the 32 policies' 11-set averages with h = 0
    pol = names_s + [f"run:{r}" for m in FOCUS for r in seed_runs(m)]
    tab = {}
    for h in ("0", "60", "inf"):
        for stat in ("mean", "cvar"):
            vals = []
            for n in pol:
                avg, _ = set_avg(S.ReplayBoot(R=1, col="is_hs"), lambda c, n=n, h=h: a13_file("E4", c, n, f"h{h}"))
                vals.append(avg[stat][0])
            tab[(h, stat)] = np.array(vals)
    res["rank_agreement_with_h0"] = {f"h{h}_{s}": fmt(ss.spearmanr(tab[("0", s)], tab[(h, s)])[0])
                                     for h in ("60", "inf") for s in ("mean", "cvar")}
    (S.OUT / "E4_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- E5
def e5():
    FR = S.A13 / "roots" / "fresh"
    days = json.load(open(FR / "fresh_days.json"))["days"]
    z = np.load(FR / "results" / "replay_windows" / "rp_fresh_4096.npz")
    ep_day = z["meta"][:, 0].astype(int)
    src = S.OUT / "E5" / "rp_fresh"
    R = 10000
    res = {"n_days": len(days), "episodes": int(len(ep_day)), "days_with_episodes": int(len(np.unique(ep_day)))}
    for col in ("is_hs", "is_bps"):
        W = np.vstack([np.ones(len(days)), np.stack([np.bincount(rng.integers(0, len(days), len(days)),
                                                                  minlength=len(days)) for _ in range(R)])])
        w = W[:, ep_day]

        def stats(name, per_stock=False):
            d = pd.read_parquet(src / f"{name}.parquet", columns=[col, "asset"])
            x, a = d[col].to_numpy(np.float64), d["asset"].astype(str).to_numpy()
            m, c = S.wstats(x, w)
            out = {"mean": m, "cvar": c}
            if per_stock:
                out["cvar_stock"] = S.per_stock_cvar(x, a, w)
            return out
        sched = {f"ac:{k}": stats(f"ac:{k}") for k in GRID}
        F_AC = {n: (v["mean"], v["cvar"]) for n, v in sched.items()}
        tw = stats("run:twap@qrr_s0", True)
        out = {"twap": {"mean": fmt(tw["mean"][0]), "cvar": fmt(tw["cvar"][0])},
               "schedules": {n: {"mean": fmt(v["mean"][0]), "cvar": fmt(v["cvar"][0])} for n, v in sched.items()}}
        for n in ("run:ac_cal@qrr_s0", "run:a9_kl@qrr_s0") + tuple(f"ctwap:{k}" for k in range(4, 11)):
            v = stats(n)
            out["schedules"][n] = {"mean": fmt(v["mean"][0]), "cvar": fmt(v["cvar"][0])}
        for m, n in FOCUS.items():
            runs = seed_runs(m)
            per = {r: stats(f"run:{r}", True) for r in runs}
            mb = {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, R, rng)["m"] for k in ("mean", "cvar", "cvar_stock")}
            c1 = mb["cvar"] - tw["cvar"]
            D, reach = d_dist(mb["mean"], mb["cvar"], F_AC)
            c2 = np.where(reach, D, -np.abs(D) - 1e-9)           # not reachable counts as supporting (PLAN.md)
            out[m] = {"mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0]), "cvar_stock": fmt(mb["cvar_stock"][0]),
                      "C1_cvar_minus_twap": fmt(c1[0]), "C1_ci95": S.interval(c1[1:]), "C1_p_one_sided": fmt((c1[1:] >= 0).mean()),
                      "C2_D_vs_F_AC": fmt(D[0]), "C2_reachable": bool(reach[0]), "C2_ci95": S.interval(D[1:]),
                      "C2_p_one_sided": fmt((c2[1:] >= 0).mean()), "share_not_reachable": fmt((~reach[1:]).mean()),
                      "mean_minus_twap": fmt(mb["mean"][0] - tw["mean"][0]),
                      "cvar_stock_minus_twap": fmt(mb["cvar_stock"][0] - tw["cvar_stock"][0])}
        p = np.array([out["stack@qr"]["C1_p_one_sided"], out["stack@qr"]["C2_p_one_sided"]])
        o = np.argsort(p)
        holm = np.empty(2)
        holm[o[0]] = min(1, 2 * p[o[0]])
        holm[o[1]] = max(holm[o[0]], min(1, p[o[1]]))
        out["confirmatory_stack"] = {"C1_p_holm": fmt(holm[0]), "C2_p_holm": fmt(holm[1]),
                                     "C1_supported": bool(holm[0] < 0.05), "C2_supported": bool(holm[1] < 0.05)}
        res[col] = out
        print(col, json.dumps(out["confirmatory_stack"]), json.dumps({m: {k: out[m][k] for k in ("mean", "cvar", "C1_cvar_minus_twap", "C2_D_vs_F_AC", "C2_reachable")} for m in FOCUS}), flush=True)
    (S.OUT / "E5_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- E3 / E6
SIMSETS = ["v2_test", "v2_oot", "v2_heldout_test", "v2_heldout_oot", "e9_hivol", "e9_horizon", "e9_size"]


def sim_stat(set_name, name, stat):
    d = pd.read_parquet(S.OUT / "SIM" / set_name / f"{name}.parquet", columns=["is_hs"])
    x = d.is_hs.to_numpy(np.float64)
    return x.mean() if stat == "mean" else S.wstats(x, np.ones((1, len(x))))[1][0]


def boot_diff(a, b, n=10000):
    da = a[rng.integers(0, len(a), (n, len(a)))].mean(1) - b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return float(a.mean() - b.mean()), S.interval(da)


def e3():
    arms = {"adv": [f"brace@qrr_hw_s{s}" for s in range(5)], "rand": [f"brace@qrr_rand_s{s}" for s in range(5)],
            "none": [f"stack@qrr_hw_s{s}" for s in range(5)]}
    res = {"simulator": {}, "replay": {}}
    for stat in ("cvar", "mean"):
        rows = {}
        for s in SIMSETS:
            v = {k: np.array([sim_stat(s, f"trun:{r}", stat) for r in rs]) for k, rs in arms.items()}
            row = {k: fmt(x.mean()) for k, x in v.items()}
            for a, b in (("adv", "none"), ("rand", "none"), ("adv", "rand")):
                d, ci = boot_diff(v[a], v[b])
                row[f"{a}-{b}"] = {"diff": fmt(d), "ci95": ci, "below0": ci[1] < 0, "above0": ci[0] > 0}
            red_adv, red_rand = row["none"] - row["adv"], row["none"] - row["rand"]
            row["rand_share_of_adv_reduction"] = fmt(red_rand / red_adv) if abs(red_adv) > 1e-9 else None
            rows[s] = row
        cnt = {c: {"below0": sum(r[c]["below0"] for r in rows.values()), "above0": sum(r[c]["above0"] for r in rows.values())}
               for c in ("adv-none", "rand-none", "adv-rand")}
        res["simulator"][stat] = {"per_set": rows, "counts": cnt,
                                  "median_rand_share": fmt(np.median([r["rand_share_of_adv_reduction"] for r in rows.values()
                                                                      if r["rand_share_of_adv_reduction"] is not None]))}
        print("sim", stat, json.dumps(cnt), res["simulator"][stat]["median_rand_share"], flush=True)
    # hardware/repro check: the stored brace s0 vs brace_hw s0 (same seed, B200) on the simulator sets
    rep = {}
    for s in SIMSETS:
        try:
            a = pd.read_parquet(S.OUT / "SIM" / s / "trun:brace@qrr_hw_s0.parquet").is_hs.to_numpy(np.float64)
            b = pd.read_parquet(S.STUDY_EP / s / "brace@qrr_s0.parquet").is_hs.to_numpy(np.float64)
            rep[s] = {"identical_orders_share": fmt(np.isclose(a, b, atol=1e-6).mean()), "mean_diff": fmt(a.mean() - b.mean())}
        except Exception as e:                              # noqa: BLE001
            rep[s] = str(e)
    res["retrain_vs_stored_brace_s0"] = rep
    # replay (12 component sets, CPU)
    RB = S.ReplayBoot(R=2000, col="is_hs")
    vals = {}
    for k, rs in arms.items():
        for r in rs:
            try:
                avg, _ = set_avg(RB, lambda c, r=r: a13_file("E3R", c, f"trun:{r}"))
                vals.setdefault(k, {})[r] = avg
            except Exception as e:                          # noqa: BLE001
                res["replay"]["missing"] = str(e)
    if len(vals) == 3:
        for stat in ("cvar", "mean"):
            mv = {k: S.seed_combine({r: v[stat] for r, v in vals[k].items()}, {"m": list(vals[k])}, RB.R, rng)["m"]
                  for k in vals}
            res["replay"][stat] = {k: fmt(v[0]) for k, v in mv.items()}
            for a, b in (("adv", "none"), ("rand", "none"), ("adv", "rand")):
                d = mv[a] - mv[b]
                res["replay"][stat][f"{a}-{b}"] = {"diff": fmt(d[0]), "ci95_two_way": S.interval(d[1:])}
        print("replay", json.dumps(res["replay"]), flush=True)
    (S.OUT / "E3_results.json").write_text(json.dumps(res, indent=1))


def e6():
    arms = {"b10": [f"stack@qr_b10_s{s}" for s in range(3)], "b1": [f"stack@qr_hw_s{s}" for s in range(3)]}
    res = {"simulator": {}, "replay": {}}
    for s in ("v2_test", "v2_oot"):
        for stat in ("mean", "cvar"):
            v = {k: np.array([sim_stat(s, f"trun:{r}", stat) for r in rs]) for k, rs in arms.items()}
            d, ci = boot_diff(v["b10"], v["b1"])
            res["simulator"][f"{s}_{stat}"] = {"b10": fmt(v["b10"].mean()), "b1": fmt(v["b1"].mean()), "diff": fmt(d), "ci95": ci}
    RB = S.ReplayBoot(R=2000, col="is_hs")
    vals = {k: {r: set_avg(RB, lambda c, r=r: a13_file("E6R", c, f"trun:{r}"))[0] for r in rs} for k, rs in arms.items()}
    for stat in ("mean", "cvar"):
        mv = {k: S.seed_combine({r: v[stat] for r, v in vals[k].items()}, {"m": list(vals[k])}, RB.R, rng)["m"] for k in vals}
        d = mv["b10"] - mv["b1"]
        res["replay"][stat] = {"b10": fmt(mv["b10"][0]), "b1": fmt(mv["b1"][0]), "diff": fmt(d[0]), "ci95_two_way": S.interval(d[1:])}
    print(json.dumps(res, indent=0), flush=True)
    (S.OUT / "E6_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6}[sys.argv[1]]()
