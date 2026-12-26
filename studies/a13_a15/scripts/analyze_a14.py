"""A14 analyses (PLAN_A14.md). python analyze_a14.py f1|f3|f4  -> out/F<k>_results.json (+ printed summary)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402
from analyze import FOCUS, GRID, d_dist, fmt, method_boot, seed_runs, set_avg, a13_file, study_file  # noqa: E402

FR = S.A13 / "roots" / "fresh"
rng = np.random.default_rng(20261128)
AC_E4 = [0.01, 1, 2, 4, 8, 32]


# ----------------------------------------------------------------------------------------------- fresh-day helpers
def fresh_weights(R, sets=("rp_fresh",)):
    days = json.load(open(FR / "fresh_days.json"))["days"]
    W = np.vstack([np.ones(len(days)), np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
                                                  for _ in range(R)])])
    epd = {s: np.load(FR / "results" / "replay_windows" / f"{s}_4096.npz")["meta"][:, 0].astype(int) for s in sets}
    return W, epd


def fstats(files_sets, W, epd, col="is_hs"):
    """files_sets: [(parquet path, set name)] pooled. Returns {'mean','cvar'} [R+1]."""
    xs, ws = [], []
    for p, s in files_sets:
        x = pd.read_parquet(p, columns=[col])[col].to_numpy(np.float64)
        assert len(x) == len(epd[s]), (p, len(x), len(epd[s]))
        xs.append(x)
        ws.append(W[:, epd[s]])
    m, c = S.wstats(np.concatenate(xs), np.concatenate(ws, 1))
    return {"mean": m, "cvar": c}


def p_less(a):
    return fmt((a[1:] >= 0).mean())


# ----------------------------------------------------------------------------------------------- F1
def f1():
    R = 10000
    res = {}
    for col in ("is_hs", "is_bps"):
        W, epd = fresh_weights(R)
        out = {}
        for h in (0, 60):
            d = S.OUT / "F1" / "rp_fresh" / f"h{h}"
            st = lambda n: fstats([(d / f"{n}.parquet", "rp_fresh")], W, epd, col)  # noqa: E731
            if not all((d / f"{n}.parquet").exists() for n in ["run:twap@qrr_s0"] + [f"ac:{k}" for k in AC_E4]):
                out[f"h{h}"] = "incomplete"
                continue
            tw = st("run:twap@qrr_s0")
            sched = {f"ac:{k}": st(f"ac:{k}") for k in AC_E4}
            F_AC = {n: (v["mean"], v["cvar"]) for n, v in sched.items()}
            deep = {}
            for j in d.glob("deep_*.json"):
                deep.update(json.load(open(j)))
            row = {"twap": {"mean": fmt(tw["mean"][0]), "cvar": fmt(tw["cvar"][0])},
                   "ac": {n: {"mean": fmt(v["mean"][0]), "cvar": fmt(v["cvar"][0])} for n, v in sched.items()}}
            for n in ("run:ac_cal@qrr_s0", "run:a9_kl@qrr_s0", "ctwap:4", "ctwap:6", "ctwap:8"):
                if (d / f"{n}.parquet").exists():
                    v = st(n)
                    row[n] = {"mean": fmt(v["mean"][0]), "cvar": fmt(v["cvar"][0])}
            for m in FOCUS:
                runs = [r for r in seed_runs(m) if (d / f"run:{r}.parquet").exists()]
                if not runs:
                    continue
                per = {r: st(f"run:{r}") for r in runs}
                mb = {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, R, rng)["m"] for k in ("mean", "cvar")}
                c1 = mb["cvar"] - tw["cvar"]
                D, reach = d_dist(mb["mean"], mb["cvar"], F_AC)
                ov = [deep.get(f"run:{r}", {}) for r in runs]
                row[m] = {"n_runs": len(runs), "mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0]),
                          "cvar_minus_twap": fmt(c1[0]), "cvar_minus_twap_pct": fmt(100 * c1[0] / tw["cvar"][0]),
                          "cvar_minus_twap_ci95": S.interval(c1[1:]), "p_cvar_below_twap": p_less(c1),
                          "mean_minus_twap": fmt(mb["mean"][0] - tw["mean"][0]),
                          "D_vs_F_AC": fmt(D[0]), "D_reachable": bool(reach[0]), "D_ci95": S.interval(D[1:]),
                          "overflow_share": fmt(sum(o.get("beyond_visible", 0) for o in ov) /
                                                max(1, sum(o.get("orders", 0) for o in ov)))}
            tw_ov = deep.get("run:twap@qrr_s0", {})
            row["twap"]["overflow_share"] = fmt(tw_ov.get("beyond_visible", 0) / max(1, tw_ov.get("orders", 0)))
            if "stack@qr" in row:
                ci = row["stack@qr"]["cvar_minus_twap_ci95"]
                row["C1_reading"] = "below TWAP (interval < 0)" if ci[1] < 0 else "not below TWAP (interval reaches 0)"
            out[f"h{h}"] = row
            print(col, f"h{h}", json.dumps({k: (row[k] if not isinstance(row.get(k), dict) else
                                                {q: row[k][q] for q in ("mean", "cvar", "cvar_minus_twap",
                                                                        "cvar_minus_twap_ci95", "D_vs_F_AC", "D_ci95")
                                                 if q in row[k]}) for k in ("twap", *FOCUS, "C1_reading") if k in row}),
                  flush=True)
        h_all = [out[k]["C1_reading"] for k in ("h0", "h60") if isinstance(out.get(k), dict) and "C1_reading" in out[k]]
        out["C1_holds_under_deeper_book"] = (len(h_all) == 2 and all(r.startswith("below") for r in h_all))
        res[col] = out
    (S.OUT / "F1_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- F3
def f3():
    R = 10000
    def complete(s):              # PLAN_A14_amend1.md: a draw counts if its windows, 5 runs and their cloneG exist
        return (FR / "results" / "replay_windows" / f"{s}_4096.npz").exists() and all(
            (S.OUT / "F3" / s / f"{k}:ppo_snes@qr_s{i}.parquet").exists() for i in range(5) for k in ("run", "cloneG"))
    sets = ("rp_fresh",) + tuple(s for s in ("rp_fresh2", "rp_fresh3", "rp_fresh4") if complete(s))
    res = {"primary_sets": list(sets)}
    for col in ("is_hs", "is_bps"):
        W, epd = fresh_weights(R, sets)
        pol_file = {s: (lambda r, s=s: S.OUT / "F3" / s / f"run:{r}.parquet") for s in ("rp_fresh2", "rp_fresh3", "rp_fresh4")}
        pol_file["rp_fresh"] = lambda r: S.OUT / "E5" / "rp_fresh" / f"run:{r}.parquet"
        cl_file = lambda s, k, r: S.OUT / "F3" / s / f"{k}:{r}.parquet"  # noqa: E731
        out = {}
        # primary H_A: BRACE + SNES minus its cloneG, CVaR95, pooled over the draws
        runs = seed_runs("ppo_snes@qr")
        dc, dm = {}, {}
        for r in runs:
            p = fstats([(pol_file[s](r), s) for s in sets], W, epd, col)
            c = fstats([(cl_file(s, "cloneG", r), s) for s in sets], W, epd, col)
            dc[r], dm[r] = p["cvar"] - c["cvar"], p["mean"] - c["mean"]
        DC = S.seed_combine(dc, {"m": runs}, R, rng)["m"]
        DM = S.seed_combine(dm, {"m": runs}, R, rng)["m"]
        out["H_A"] = {"sets": list(sets), "cvar_policy_minus_cloneG": fmt(DC[0]), "ci95": S.interval(DC[1:]),
                      "ci90_one_sided_upper": float(np.percentile(DC[1:], 95)), "p_one_sided": p_less(DC),
                      "supported": bool(p_less(DC) < 0.05), "mean_policy_minus_cloneG": fmt(DM[0]),
                      "mean_ci95": S.interval(DM[1:]), "per_seed_cvar_diff": {r: fmt(dc[r][0]) for r in runs}}
        print(col, "H_A", json.dumps(out["H_A"]), flush=True)
        # secondary on rp_fresh: every method, G and A, share of the tail reduction vs TWAP reproduced
        W1, epd1 = fresh_weights(R, ("rp_fresh",))
        tw = fstats([(S.OUT / "E5" / "rp_fresh" / "run:twap@qrr_s0.parquet", "rp_fresh")], W1, epd1, col)
        sec = {}
        for m in FOCUS:
            rr = seed_runs(m)
            row = {}
            for k in ("cloneG", "cloneA"):
                if not all(cl_file("rp_fresh", k, r).exists() for r in rr):
                    row[k] = "incomplete"
                    continue
                pc, cc, pm, cm = {}, {}, {}, {}
                for r in rr:
                    p = fstats([(pol_file["rp_fresh"](r), "rp_fresh")], W1, epd1, col)
                    c = fstats([(cl_file("rp_fresh", k, r), "rp_fresh")], W1, epd1, col)
                    pc[r], cc[r], pm[r], cm[r] = p["cvar"], c["cvar"], p["mean"], c["mean"]
                d = S.seed_combine({r: pc[r] - cc[r] for r in rr}, {"m": rr}, R, rng)["m"]
                dmn = S.seed_combine({r: pm[r] - cm[r] for r in rr}, {"m": rr}, R, rng)["m"]
                share = {r: fmt((tw["cvar"][0] - cc[r][0]) / (tw["cvar"][0] - pc[r][0])) if tw["cvar"][0] != pc[r][0]
                         else None for r in rr}
                sv = [v for v in share.values() if v is not None]
                row[k] = {"cvar_policy_minus_clone": fmt(d[0]), "ci95": S.interval(d[1:]), "p_less": p_less(d),
                          "mean_policy_minus_clone": fmt(dmn[0]), "mean_ci95": S.interval(dmn[1:]),
                          "share_of_tail_reduction_vs_twap_reproduced": {"min": min(sv), "mean": fmt(np.mean(sv)),
                                                                         "max": max(sv)} if sv else None,
                          "per_seed": {r: {"cvar_diff": fmt(pc[r][0] - cc[r][0]), "share": share[r]} for r in rr}}
            sec[m] = row
            print(col, "secondary", m, json.dumps({k: (v if isinstance(v, str) else {q: v[q] for q in
                  ("cvar_policy_minus_clone", "ci95", "mean_policy_minus_clone", "share_of_tail_reduction_vs_twap_reproduced")})
                  for k, v in row.items()}), flush=True)
        out["secondary_rp_fresh"] = sec
        res[col] = out
    (S.OUT / "F3_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- F4
def f4():
    methods = sorted({p.stem.rsplit("_s", 1)[0] for p in (S.STUDY_EP / "rp_test").glob("*@*_s*.parquet")})
    res = {"n_methods": len(methods)}
    for col in ("is_hs", "is_bps"):
        RB = S.ReplayBoot(R=2000, col=col)
        fam = {"AC-MO": [f"ac:{k}" for k in GRID], "AC-passive": [f"aclo:{k}" for k in GRID],
               "AC-cont": [f"acc:{k}" for k in GRID], "cTWAP": [f"ctwap:{k}" for k in range(4, 11)]}
        sched = {}
        for names in fam.values():
            for n in names:
                avg, _ = set_avg(RB, lambda c, n=n: a13_file("E1", c, n))
                sched[n] = (avg["mean"], avg["cvar"])
        F_AC = {n: sched[n] for n in fam["AC-MO"]}
        rows = {}
        for m in methods:
            try:
                mb, _, runs = method_boot(RB, m)
            except Exception as e:  # noqa: BLE001
                rows[m] = {"error": str(e)[:200]}
                continue
            F_S = dict(sched)                       # E1's schedule families (the 14 standard ones are rows here)
            row = {"n_runs": len(runs), "mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0])}
            for fname, Fr in (("F_AC", F_AC), ("F_S", F_S)):
                D, reach = d_dist(mb["mean"], mb["cvar"], Fr)
                c = np.where(reach, D, -np.abs(D) - 1e-9)
                row[fname] = {"D": fmt(D[0]), "reachable": bool(reach[0]), "ci95": S.interval(D[1:]),
                              "p_D_below0": fmt((c[1:] >= 0).mean()), "p_D_above0": fmt((D[1:] <= 0).mean()),
                              "dominated_by_one_point": bool(any(Fr[n][0][0] <= mb["mean"][0] and Fr[n][1][0] <= mb["cvar"][0]
                                                                 for n in Fr))}
            rows[m] = row
            print(col, m, row["mean"], row["cvar"], row["F_AC"]["D"], row["F_AC"]["ci95"], flush=True)
        ok = [m for m in rows if "error" not in rows[m]]
        for fname in ("F_AC", "F_S"):
            for side in ("p_D_below0", "p_D_above0"):
                p = np.array([rows[m][fname][side] for m in ok])
                o = np.argsort(p)
                q = np.empty(len(p))
                q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
                for m, qq in zip(ok, np.minimum(q, 1)):
                    rows[m][fname]["q_BH_" + side[2:]] = fmt(qq)
        learned = [m for m in ok if m.split("@")[0] not in S.STANDARD]
        summ = {}
        for fname in ("F_AC", "F_S"):
            summ[fname] = {"methods": len(ok), "learned": len(learned),
                           "D_below0_BH": sorted(m for m in ok if rows[m][fname]["q_BH_D_below0"] < 0.05),
                           "D_above0_BH_learned": sum(rows[m][fname]["q_BH_D_above0"] < 0.05 for m in learned),
                           "D_point_below0": sorted(m for m in ok if rows[m][fname]["D"] < 0),
                           "dominated_by_one_point_learned": sum(rows[m][fname]["dominated_by_one_point"] for m in learned)}
        res[col] = {"summary": summ, "methods": rows}
        print(col, json.dumps(summ), flush=True)
    (S.OUT / "F4_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- S7 (amendment 2)
S7SETS = ["e9_hivol", "e9_horizon", "e9_size", "e5_knn", "e5_abm", "e5_gen"]


def s7():
    """Stress / unseen simulators: D of every stored method against the AC-MO grid evaluated there (order and seed
    bootstrap, paired by common random numbers), per set and averaged over the sets that passed the gate."""
    R = 2000
    methods = sorted({p.stem.rsplit("_s", 1)[0] for p in (S.STUDY_EP / "e9_hivol").glob("*@*_s*.parquet")})
    res = {"sets": {}, "avg": {}}
    per_set_vals = {}
    for s in S7SETS:
        d = S.OUT / "S7" / s
        if list(d.glob("gate_FAIL_*.json")) or not all((d / f"ac:{k}.parquet").exists() for k in GRID):
            res["sets"][s] = "gate failed or incomplete"
            continue
        n = len(pd.read_parquet(d / "ac:1.parquet", columns=["is_hs"]))
        W = np.vstack([np.ones(n), np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(R)])])
        ld = lambda f: pd.read_parquet(f, columns=["is_hs"]).is_hs.to_numpy(np.float64)  # noqa: E731
        ac = {f"ac:{k}": S.wstats(ld(d / f"ac:{k}.parquet"), W) for k in GRID}
        rows, vals = {}, {}
        for m in methods:
            runs = sorted(p.stem for p in (S.STUDY_EP / s).glob(f"{m}_s*.parquet"))
            if not runs:
                continue
            per = {r: S.wstats(ld(S.STUDY_EP / s / f"{r}.parquet"), W) for r in runs}
            pm = S.seed_combine({r: per[r][0] for r in runs}, {"m": runs}, R, rng)["m"]
            pc = S.seed_combine({r: per[r][1] for r in runs}, {"m": runs}, R, rng)["m"]
            D, rc = d_dist(pm, pc, ac)
            c = np.where(rc, D, -np.abs(D) - 1e-9)
            rows[m] = {"mean": fmt(pm[0]), "cvar": fmt(pc[0]), "D": fmt(D[0]), "reachable": bool(rc[0]),
                       "ci95": S.interval(D[1:]), "p_D_below0": fmt((c[1:] >= 0).mean()), "p_D_above0": fmt((D[1:] <= 0).mean())}
            vals[m] = (pm, pc)
        ok = list(rows)
        for side in ("p_D_below0", "p_D_above0"):
            pv = np.array([rows[m][side] for m in ok])
            o = np.argsort(pv)
            q = np.empty(len(pv))
            q[o] = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
            for m, qq in zip(ok, np.minimum(q, 1)):
                rows[m]["q_BH_" + side[2:]] = fmt(qq)
        learned = [m for m in ok if m.split("@")[0] not in S.STANDARD]
        cv_order = sorted(ok, key=lambda m: rows[m]["cvar"])
        res["sets"][s] = {"ac": {k: {"mean": fmt(v[0][0]), "cvar": fmt(v[1][0])} for k, v in ac.items()},
                          "learned_D_below0_BH": sorted(m for m in learned if rows[m]["q_BH_D_below0"] < 0.05),
                          "learned_D_above0_BH": sum(rows[m]["q_BH_D_above0"] < 0.05 for m in learned),
                          "n_learned": len(learned), "cvar_rank": {m: cv_order.index(m) + 1 for m in FOCUS if m in rows},
                          "cvar_best5": cv_order[:5], "methods": rows}
        per_set_vals[s] = (vals, ac)
        print(s, json.dumps({k: res["sets"][s][k] for k in ("learned_D_below0_BH", "learned_D_above0_BH", "n_learned",
                                                              "cvar_rank", "cvar_best5")}),
              {m: (rows[m]["mean"], rows[m]["cvar"], rows[m]["D"], rows[m]["ci95"]) for m in FOCUS if m in rows}, flush=True)
    good = list(per_set_vals)
    if good:
        common = set.intersection(*[set(per_set_vals[s][0]) for s in good])
        acA = {k: (np.mean([per_set_vals[s][1][k][0] for s in good], 0), np.mean([per_set_vals[s][1][k][1] for s in good], 0))
               for k in per_set_vals[good[0]][1]}
        for m in sorted(common):
            pm = np.mean([per_set_vals[s][0][m][0] for s in good], 0)
            pc = np.mean([per_set_vals[s][0][m][1] for s in good], 0)
            D, rc = d_dist(pm, pc, acA)
            res["avg"][m] = {"mean": fmt(pm[0]), "cvar": fmt(pc[0]), "D": fmt(D[0]), "ci95": S.interval(D[1:]),
                             "reachable": bool(rc[0])}
        res["avg_sets"] = good
        print("avg", {m: res["avg"][m] for m in FOCUS if m in res["avg"]}, flush=True)
    (S.OUT / "S7_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- post hoc: continuous AC on fresh days
def f3acc():
    """Post hoc (after H_A): the focus policies on rp_fresh against continuous-order AC (acc) and against every
    schedule evaluated there (AC-MO, acc, compressed TWAP, ac_cal, a9_kl). Registered replay rule; days x seeds."""
    R = 10000
    W, epd = fresh_weights(R)
    e5, acc_dir = S.OUT / "E5" / "rp_fresh", S.OUT / "F3ACC" / "rp_fresh"
    st = lambda f: fstats([(f, "rp_fresh")], W, epd)  # noqa: E731
    accs = {f"acc:{k}": st(acc_dir / f"acc:{k}.parquet") for k in GRID if (acc_dir / f"acc:{k}.parquet").exists()}
    acs = {f"ac:{k}": st(e5 / f"ac:{k}.parquet") for k in GRID}
    oth = {n: st(e5 / f"{n}.parquet") for n in ["run:ac_cal@qrr_s0", "run:a9_kl@qrr_s0"] + [f"ctwap:{k}" for k in range(4, 11)]}
    fr = {"F_acc": {n: (v["mean"], v["cvar"]) for n, v in accs.items()},
          "F_all": {n: (v["mean"], v["cvar"]) for n, v in {**accs, **acs, **oth}.items()}}
    res = {"n_acc": len(accs), "acc": {n: {"mean": fmt(v["mean"][0]), "cvar": fmt(v["cvar"][0])} for n, v in accs.items()},
           "min_cvar_any_schedule": fmt(min(v[1][0] for v in fr["F_all"].values()))}
    for m in FOCUS:
        runs = seed_runs(m)
        per = {r: st(e5 / f"run:{r}.parquet") for r in runs}
        mb = {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, R, rng)["m"] for k in ("mean", "cvar")}
        row = {"mean": fmt(mb["mean"][0]), "cvar": fmt(mb["cvar"][0])}
        for fn_, Fr in fr.items():
            D, rc = d_dist(mb["mean"], mb["cvar"], Fr)
            c = np.where(rc, D, -np.abs(D) - 1e-9)
            row[fn_] = {"D": fmt(D[0]), "reachable": bool(rc[0]), "ci95": S.interval(D[1:]),
                        "p_D_below0": p_less(c), "p_D_above0": fmt((D[1:] <= 0).mean()),
                        "share_resamples_cvar_below_frontier_min": fmt((~rc[1:]).mean()),
                        "dominated_by": [n for n in Fr if Fr[n][0][0] <= mb["mean"][0] and Fr[n][1][0] <= mb["cvar"][0]]}
        res[m] = row
        print(m, json.dumps(row), flush=True)
    (S.OUT / "F3ACC_results.json").write_text(json.dumps(res, indent=1))


def f3h0():
    """Post hoc (after H_A and F1): BRACE + SNES minus its clones under the deeper book (h = 0) on rp_fresh. At h = 0 the
    inventory path is the registered one (only prices beyond the visible book change), so the E5 clone paths apply."""
    R = 10000
    W, epd = fresh_weights(R)
    pol, cl = S.OUT / "F1" / "rp_fresh" / "h0", S.OUT / "F3" / "rp_fresh" / "h0"
    st = lambda f: fstats([(f, "rp_fresh")], W, epd)  # noqa: E731
    runs = seed_runs("ppo_snes@qr")
    res = {}
    for k in ("cloneG", "cloneA"):
        if not all((cl / f"{k}:{r}.parquet").exists() for r in runs):
            res[k] = "incomplete"
            continue
        dc, dm = {}, {}
        for r in runs:
            p_, c_ = st(pol / f"run:{r}.parquet"), st(cl / f"{k}:{r}.parquet")
            dc[r], dm[r] = p_["cvar"] - c_["cvar"], p_["mean"] - c_["mean"]
        DC = S.seed_combine(dc, {"m": runs}, R, rng)["m"]
        DM = S.seed_combine(dm, {"m": runs}, R, rng)["m"]
        res[k] = {"cvar_policy_minus_clone": fmt(DC[0]), "ci95": S.interval(DC[1:]), "p_less": p_less(DC),
                  "mean_policy_minus_clone": fmt(DM[0]), "mean_ci95": S.interval(DM[1:]),
                  "per_seed": {r: fmt(dc[r][0]) for r in runs}}
        print(k, json.dumps(res[k]), flush=True)
    (S.OUT / "F3H0_results.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------- A15 (PLAN_A15.md)
HELDOUT = {"AMD", "META", "FB", "INTC", "NVDA"}


def fstats_sub(files_sets, W, epd, keep, col="is_hs"):
    xs, ws = [], []
    for p, s in files_sets:
        d = pd.read_parquet(p, columns=[col, "asset"])
        m = keep(d["asset"].astype(str).to_numpy())
        assert len(d) == len(epd[s]), (p, len(d))
        xs.append(d[col].to_numpy(np.float64)[m])
        ws.append(W[:, epd[s]][:, m])
    mu, cv = S.wstats(np.concatenate(xs), np.concatenate(ws, 1))
    return {"mean": mu, "cvar": cv}


def f15():
    R = 10000
    arms = {"brace": [f"brace@qrr_s{i}" for i in range(5)], "noadv": [f"stack@qrr_s{i}" for i in range(5)]}
    def complete(s):
        return all((S.OUT / "F15" / s / f"run:{r}.parquet").exists() for rr in arms.values() for r in rr)
    sets = tuple(s for s in ("rp_fresh", "rp_fresh2", "rp_fresh3", "rp_fresh4") if complete(s))
    res = {"draws": list(sets)}
    if "rp_fresh" not in sets:
        res["status"] = "rp_fresh incomplete"
        (S.OUT / "F15_results.json").write_text(json.dumps(res, indent=1)); print(res); return
    tw_file = {"rp_fresh": S.OUT / "E5" / "rp_fresh" / "run:twap@qrr_s0.parquet"}
    tw_file.update({s: S.OUT / "F3" / s / "run:twap@qrr_s0.parquet" for s in ("rp_fresh2", "rp_fresh3", "rp_fresh4")})
    groups = {"heldout": lambda a: np.isin(a, list(HELDOUT)), "training": lambda a: ~np.isin(a, list(HELDOUT)),
              "all": lambda a: np.ones(len(a), bool)}
    for col in ("is_hs", "is_bps"):
        W, epd = fresh_weights(R, sets)
        out = {}
        for gname, keep in groups.items():
            arm_stats = {}
            for arm, runs in arms.items():
                per = {r: fstats_sub([(S.OUT / "F15" / s / f"run:{r}.parquet", s) for s in sets], W, epd, keep, col) for r in runs}
                arm_stats[arm] = {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, R, rng)["m"] for k in ("mean", "cvar")}
            tw = fstats_sub([(tw_file[s], s) for s in sets], W, epd, keep, col)
            dc = arm_stats["brace"]["cvar"] - arm_stats["noadv"]["cvar"]
            dm = arm_stats["brace"]["mean"] - arm_stats["noadv"]["mean"]
            out[gname] = {"brace": {"mean": fmt(arm_stats["brace"]["mean"][0]), "cvar": fmt(arm_stats["brace"]["cvar"][0])},
                          "noadv": {"mean": fmt(arm_stats["noadv"]["mean"][0]), "cvar": fmt(arm_stats["noadv"]["cvar"][0])},
                          "twap": {"mean": fmt(tw["mean"][0]), "cvar": fmt(tw["cvar"][0])},
                          "cvar_brace_minus_noadv": fmt(dc[0]), "ci95": S.interval(dc[1:]), "p_one_sided": p_less(dc),
                          "cvar_pct_of_noadv": fmt(100 * dc[0] / arm_stats["noadv"]["cvar"][0]),
                          "mean_brace_minus_noadv": fmt(dm[0]), "mean_ci95": S.interval(dm[1:]),
                          "brace_cvar_minus_twap": fmt(arm_stats["brace"]["cvar"][0] - tw["cvar"][0]),
                          "noadv_cvar_minus_twap": fmt(arm_stats["noadv"]["cvar"][0] - tw["cvar"][0])}
            print(col, gname, json.dumps(out[gname]), flush=True)
        out["H_B_supported"] = bool(out["heldout"]["p_one_sided"] < 0.05)
        res[col] = out
    (S.OUT / "F15_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"f1": f1, "f3": f3, "f4": f4, "s7": s7, "f3acc": f3acc, "f3h0": f3h0, "f15": f15}[sys.argv[1]]()
