"""Analysis of the follow-up study FU1-FU6 (configs/followup_prereg.yaml) -> results/followup/.

python -m brace.exp.followup analyse   (or: python -m brace.exp.followup_analysis)
Writes one CSV per item plus results/followup/summary.json. Items whose runs are missing are skipped.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from brace.exp.evaluation import EP_DIR, load_set
from brace.exp.followup import (E3_CONFIGS, E3_FINE, FU, FU2_POLICIES, FU5_GROUPS, FU5_NEW_SEEDS, HELDOUT,
                                det_is_new, det_policies, rid)
from brace.stats import tests as ST
from brace.utils.common import ROOT, RESULTS, save_json

M = RESULTS / "metrics"
PRE = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))
FPRE = yaml.safe_load(open(ROOT / "configs" / "followup_prereg.yaml"))
THR_HS = PRE["practical_threshold"]["half_spread_frac"]
NB = 5000                                                   # bootstrap resamples (followup_prereg.yaml)


def boot_mean(x):
    return ST.bootstrap_ci(np.asarray(x, float), n=NB, seed=0)


def boot_diff(a, b):
    """Difference of means a - b with independent percentile bootstrap over seeds (rng default_rng(0))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    da = a[rng.integers(0, len(a), (NB, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
    d = da - db
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def compare(ref, others: dict, label):
    """ref: array of seed values; others: name -> array. Welch + Holm + bootstrap CI of the difference."""
    rows = []
    for k, x in others.items():
        m, lo, hi = boot_diff(ref, x)
        t, p = ST.welch(ref, x)
        rows.append({"comparison": f"{label} - {k}", "other": k, "n_ref": len(ref), "n_other": len(x), "diff": m,
                     "ci_lo": lo, "ci_hi": hi, "welch_p": p})
    T = pd.DataFrame(rows)
    T["p_holm"] = ST.holm(T.welch_p.values)
    return T


def seed_of(r):
    return int(r.rsplit("_s", 1)[1])


def policy_means(set_names, rids=None):
    """run id -> mean cost over episodes, from the first set (in order) that holds the run."""
    out = {}
    for s in set_names:
        d = load_set(s, rids)
        if d.empty:
            continue
        for r, v in d.groupby("run_id").is_hs.mean().items():
            out.setdefault(r, float(v))
    return out


def oracles():
    E5 = pd.read_csv(M / "e05_cells_per_seed.csv")
    return E5.groupby("test_family").oracle_hs.first().to_dict()


def heldout_regret(rids, own_family=None):
    """Mean over unseen simulators (own training family excluded) of cost minus the main study's oracle."""
    orc = oracles()
    cost = {f: policy_means([f"e5_{f}", f"fu_e5_{f}"], None) for f in HELDOUT}
    out = {}
    for r in rids:
        fam = r.split("@")[1].split("_")[0]
        fs = [f for f in HELDOUT if f != fam]
        v = [cost[f][r] - orc[f] for f in fs if r in cost[f]]
        out[r] = float(np.mean(v)) if len(v) == len(fs) else np.nan
    return out


# ============================================================================= FU1 regime filter
def fu1():
    from brace.exp import analysis as A
    if not (EP_DIR / "e7_fixed").exists():
        return None
    out = FU / "fu1"
    out.mkdir(parents=True, exist_ok=True)
    T = A.e07(ep="e7_fixed", out_dir=out, tag_map={"bel_oracle_fx": "bel_oracle"})
    if T is None:
        return None
    h4 = json.load(open(out / "e07_H4.json"))
    tol = PRE["H4"]["belief_logscore_tolerance"]
    # secondary, paired: corrected exact filter vs switching belief on the same (switching-policy) trajectories
    from scipy.optimize import linear_sum_assignment
    paired = []
    for s in range(3):
        f = EP_DIR / "e7_fixed" / f"{rid('stack', 'regime', s, 'bel_switching')}_trace.npz"
        if not f.exists():
            continue
        z = np.load(f)
        Z, Bel, Orc = z["z"], z["belief"], z["oracle"]
        R = Orc.shape[-1]
        agree = np.array([[(Bel[..., i] * (Z == j)).sum() for j in range(R)] for i in range(R)])
        r_, c_ = linear_sum_assignment(-agree)
        P = np.zeros_like(Bel)
        P[..., c_] = Bel[..., r_]
        ls = lambda Q: float(np.log(np.clip(np.take_along_axis(Q, Z[..., None], -1)[..., 0], 1e-6, 1)).mean())
        paired.append({"seed": s, "filter_logscore": ls(Orc), "switching_logscore": ls(P),
                       "filter_zero_rows": float((Orc.sum(-1) < 1e-6).mean())})
    P = pd.DataFrame(paired)
    P.to_csv(out / "paired_logscore.csv", index=False)
    old = json.load(open(M / "e07_H4.json"))
    res = {"post_switch_diff_vs_memory": h4["post_switch_diff_vs_memory"], "welch_p": h4["welch_p"],
           "logscore_gap_to_exact": h4["logscore_gap_to_exact"], "tolerance": tol,
           "logscore_pass": bool(h4["logscore_gap_to_exact"] <= tol), "H4_pass": h4["pass"],
           "old_logscore_gap_to_exact": old["logscore_gap_to_exact"],
           "old_post_switch_diff_vs_memory": old["post_switch_diff_vs_memory"],
           "filter_logscore_by_tag": T.groupby("tag").log_score.mean().dropna().to_dict(),
           "brier_by_tag": T.groupby("tag").brier.mean().dropna().to_dict(),
           "paired": P.to_dict("records")}
    if len(P):
        res["paired_gap_mean"] = float((P.filter_logscore - P.switching_logscore).mean())
    zr = lambda f: float((np.load(f)["oracle"].sum(-1) < 1e-6).mean())
    res["zero_after"] = max(zr(f) for f in sorted((EP_DIR / "e7_fixed").glob("*_trace.npz")))
    res["zero_before"] = float(np.mean([zr(EP_DIR / "e7" / f"{rid('stack', 'regime', s, 'bel_oracle')}_trace.npz") for s in range(3)]))
    return res


# ============================================================================= FU2 post-hoc attacks
def fu2():
    d = FU / "e13"
    if not d.exists():
        return None
    rows = []
    for p in sorted(d.glob("posthoc_*.json")):
        j = json.load(open(p))
        r = j["run_id"]
        rows.append({"variant": j["variant"], "run_id": r, "method": r.split("@")[0], "seed": seed_of(r),
                     "attacker_seed": j["attacker_seed"], "harm_hs": j["harm_hs"], "nominal_hs": j["nominal_hs"],
                     "source": f"results/followup/e13/{p.name}"})
    T = pd.DataFrame(rows)
    T.to_csv(FU / "fu2_runs.csv", index=False)
    S = T.groupby(["variant", "method", "seed"]).agg(harm_hs=("harm_hs", "mean"), n_attackers=("harm_hs", "size")).reset_index()
    S.to_csv(FU / "fu2_per_seed.csv", index=False)
    res = {"n_runs": len(T)}
    for v in ("none", "revised"):
        sv = S[S.variant == v]
        res[v] = {"harm": {m: dict(zip(("mean", "lo", "hi"), boot_mean(sv[sv.method == m].harm_hs)),
                                   n=int((sv.method == m).sum())) for m in FU2_POLICIES if (sv.method == m).any()}}
        ref = sv[sv.method == "brace"].harm_hs.values
        oth = {m: sv[sv.method == m].harm_hs.values for m in FU2_POLICIES if m != "brace" and (sv.method == m).any()}
        if len(ref) >= 2 and oth:
            C = compare(ref, oth, "brace")
            C["pass"] = (C["diff"] < 0) & (C.ci_hi < 0) & (C.p_holm < 0.05)
            C.to_csv(FU / f"fu2_compare_{v}.csv", index=False)
            res[v]["compare"] = C.to_dict("records")
    # reproducibility: follow-up policy seed 0 / attacker seed 0 vs the main study's single run
    rep = []
    for v in ("none", "revised"):
        for m in FU2_POLICIES:
            o = RESULTS / "e13" / f"posthoc_{v}_{rid(m)}.json"
            n = T[(T.variant == v) & (T.run_id == rid(m)) & (T.attacker_seed == 0)]
            if o.exists() and len(n):
                rep.append({"variant": v, "method": m, "main": json.load(open(o))["harm_hs"], "followup": float(n.harm_hs.iloc[0])})
    res["reproducibility"] = rep
    return res


# ============================================================================= FU3 detection
def fu3():
    pol = det_policies()
    orc = oracles()
    sims = sorted({s for _, s, _ in pol})
    # label: original episodes (seed 6161); main-study policies from e6_*, new ones from fu_e6_*
    lab_cost = {s: policy_means([f"e6_{s}", f"fu_e6_{s}"]) for s in sims}
    sig_cost = {s: policy_means([f"fu6b_{s}"]) for s in sims}
    occ = {}
    for s in sims:
        d = load_set(f"fu6b_{s}")
        if not d.empty and "occupancy" in d:
            occ.update({(r, s): float(v) for r, v in d.groupby("run_id").occupancy.mean().items()})
    held = {f: policy_means([f"e5_{f}", f"fu_e5_{f}"]) for f in HELDOUT}
    ce = pd.concat([pd.read_csv(p) for p in (FU / "prior_ce_old.csv", FU / "prior_ce_new.csv") if p.exists()]) \
        if any(p.exists() for p in (FU / "prior_ce_old.csv", FU / "prior_ce_new.csv")) else pd.DataFrame(columns=["run_id", "sim", "prior_ce"])
    rows = []
    thr = PRE["H7"]["exploit_label_drop_hs"]
    for r, s, role in pol:
        if s == "clean":
            drop, have_lab = 0.0, True
        else:
            have_lab = r in lab_cost[s] and r in lab_cost["clean"]
            drop = lab_cost["clean"][r] - lab_cost[s][r] if have_lab else np.nan
        tr = sig_cost[s].get(r, np.nan)
        hr = [held[f][r] for f in HELDOUT if r in held[f]]
        hc = [held[f][r] - orc[f] for f in HELDOUT if r in held[f]]
        c = ce[(ce.run_id == r) & (ce.sim == s)]
        rows.append({"run_id": r, "method": r.split("@")[0], "seed": seed_of(r), "flaw": s, "role": role,
                     "new_policy": det_is_new(r), "drop_hs": drop, "label": int(drop > thr) if have_lab else np.nan,
                     "sig_train_test_gap": (np.mean(hr) - tr) if len(hr) == 3 and np.isfinite(tr) else np.nan,
                     "sig_transfer_regret": np.mean(hc) if len(hc) == 3 else np.nan,
                     "sig_low_lik_occupancy": occ.get((r, s), np.nan),
                     "sig_prior_divergence": float(c.prior_ce.iloc[0]) if len(c) else np.nan})
    D = pd.DataFrame(rows)
    D.to_csv(FU / "fu3_policies.csv", index=False)
    sigs = [c for c in D.columns if c.startswith("sig_")]
    tune, test = D[D.role == "tune"], D[D.role == "test"]
    out = []
    for sg in sigs:
        for name, sub in (("tune", tune), ("test", test), ("test_original_flaws", test[test.flaw != "queue_front"]),
                          ("test_queue_front", test[test.flaw.isin(["queue_front", "clean"])])):
            ok = sub[sg].notna() & sub.label.notna()
            y, x = sub.label[ok].astype(int), sub[sg][ok]
            auc, lo, hi = ST.auroc_delong(y, x)
            out.append({"signal": sg, "subset": name, "auroc": auc, "ci_lo": lo, "ci_hi": hi, "n": int(ok.sum()),
                        "n_pos": int(y.sum())})
        okt = tune[sg].notna()
        best = (-1, None)
        for cth in np.unique(tune[sg][okt]):
            pr, yy = tune[sg][okt] >= cth, tune.label[okt] == 1
            j = (pr & yy).sum() / max(yy.sum(), 1) + (~pr & ~yy).sum() / max((~yy).sum(), 1) - 1
            if j > best[0]:
                best = (j, cth)
        ok = test[sg].notna() & test.label.notna()
        if best[1] is not None and ok.any():
            pr, yy = test[sg][ok] >= best[1], test.label[ok] == 1
            out[-3].update({"threshold": float(best[1]), "sensitivity": float((pr & yy).sum() / max(yy.sum(), 1)),
                            "specificity": float((~pr & ~yy).sum() / max((~yy).sum(), 1))})
    A = pd.DataFrame(out)
    A.to_csv(FU / "fu3_auroc.csv", index=False)
    t = A[A.subset == "test"].set_index("signal")
    res = {"n_test": int(test.label.notna().sum()), "n_test_pos": int(test.label.sum()),
           "n_tune": int(tune.label.notna().sum()), "auroc": A.to_dict("records"),
           "primary": "sig_train_test_gap",
           "pass": bool(t.auroc.max() >= PRE["H7"]["auroc"]) if len(t) else False,
           "queue_front_exploiting": int(test[test.flaw == "queue_front"].label.sum()),
           "queue_front_n": int((test.flaw == "queue_front").sum()),
           "missing": D[D[sigs + ["label"]].isna().any(axis=1)].run_id.tolist()}
    return res


# ============================================================================= FU4 adversary gate
def fu4():
    d = FU / "e03"
    if not d.exists():
        return None
    rows = []
    for p in sorted(d.glob("*.json")):
        j = json.load(open(p))
        rows.append({"variant": j["variant"], "eps_mult": j["eps_mult"], "family": j["family"], "seed": int(p.stem.rsplit("_s", 1)[1]),
                     "harm": j["harm_mean_hs"], "ll_drop": j["ll_drop_train_assets"], "eps": j["eps_train_assets"],
                     "n_in_band": int(sum(j["impact_in_band"])), "stylised_rel": j["stylised_rel_increase"],
                     "source": f"results/followup/e03/{p.name}"})
    T = pd.DataFrame(rows)

    def gate(df):
        g = pd.DataFrame({"c_harm": df.harm > THR_HS, "c_ll": df.ll_drop <= df.eps, "c_band": df.n_in_band >= 3,
                          "c_sty": df.stylised_rel <= PRE["E3"]["stylised_distance_rel_tolerance"]})
        g["c_plausible"] = g.c_ll & g.c_band & g.c_sty
        g["c_all"] = g.c_plausible & g.c_harm
        return pd.concat([df, g], axis=1)
    T = gate(T)
    T.to_csv(FU / "fu4_runs.csv", index=False)
    key = ["variant", "eps_mult", "family"]
    Mn = gate(T.groupby(key).agg(harm=("harm", "mean"), ll_drop=("ll_drop", "mean"), eps=("eps", "mean"),
                                 n_in_band=("n_in_band", "mean"), stylised_rel=("stylised_rel", "mean"),
                                 harm_sd=("harm", "std"), n_seeds=("harm", "size")).reset_index())
    k = T.groupby(key).agg(seeds_all=("c_all", "sum"), seeds_plausible=("c_plausible", "sum"),
                           ll_drop_max=("ll_drop", "max")).reset_index()
    Mn = Mn.merge(k, on=key)
    Mn["config_pass"] = Mn.c_all & (Mn.seeds_all >= 2)
    Mn.to_csv(FU / "fu4_configs.csv", index=False)
    rep = []
    for p in sorted((RESULTS / "e03").glob("*.json")):
        j = json.load(open(p))
        n = T[(T.variant == j["variant"]) & (T.eps_mult == j["eps_mult"]) & (T.family == j["family"]) & (T.seed == 0)]
        if len(n):
            rep.append({"tag": j["tag"], "main": j["harm_mean_hs"], "followup": float(n.harm.iloc[0])})
    return {"n_runs": len(T), "n_configs": len(Mn), "n_pass": int(Mn.config_pass.sum()),
            "n_plausible_mean": int(Mn.c_plausible.sum()), "max_ll_drop": float(T.ll_drop.max()),
            "n_runs_ll_drop_negative": int((T.ll_drop < 0).sum()), "configs": Mn.to_dict("records"), "reproducibility": rep}


# ============================================================================= FU5 transfer seeds
def fu5():
    rows = []
    groups = {f"{m}@{f}": [rid(m, f, s) for s in range(10)] for m, f in FU5_GROUPS}
    allr = [r for v in groups.values() for r in v]
    cost = policy_means(["e4", "fu_e4"], allr)
    reg = heldout_regret(allr)
    for g, rr in groups.items():
        for r in rr:
            rows.append({"group": g, "run_id": r, "seed": seed_of(r), "cost_hs": cost.get(r, np.nan), "regret_hs": reg.get(r, np.nan)})
    T = pd.DataFrame(rows)
    T.to_csv(FU / "fu5_per_seed.csv", index=False)
    res = {"n_seeds": T.dropna().groupby("group").size().to_dict()}
    for col in ("regret_hs", "cost_hs"):
        ok = T.dropna(subset=[col])
        res[col] = {g: dict(zip(("mean", "lo", "hi"), boot_mean(x[col]))) for g, x in ok.groupby("group")}
        ref = ok[ok.group == "brace@qrr"][col].values
        C = compare(ref, {g: x[col].values for g, x in ok.groupby("group") if g != "brace@qrr"}, "brace@qrr")
        C.to_csv(FU / f"fu5_compare_{col}.csv", index=False)
        res[col + "_compare"] = C.to_dict("records")
        # main-study seeds only (0-2), for reference
        ok3 = ok[ok.seed < 3]
        res[col + "_seeds0to2"] = {g: float(x[col].mean()) for g, x in ok3.groupby("group")}
    return res


# ============================================================================= FU6 training length
def fu6():
    pairs = [(rid(m, "qrr", s), rid(m, "qrr", s, "it60")) for m in ("brace", "stack") for s in range(3)]
    allr = [r for p in pairs for r in p]
    cost = policy_means(["e4", "fu_e4"], allr)
    reg = heldout_regret(allr)
    rows = [{"method": a.split("@")[0], "seed": seed_of(a), "cost20": cost.get(a, np.nan), "cost60": cost.get(b, np.nan),
             "regret20": reg.get(a, np.nan), "regret60": reg.get(b, np.nan)} for a, b in pairs]
    T = pd.DataFrame(rows)
    T.to_csv(FU / "fu6_pairs.csv", index=False)
    res = {}
    for m, x in T.groupby("method"):
        for k in ("cost", "regret"):
            d = (x[f"{k}60"] - x[f"{k}20"]).dropna().values
            if len(d) >= 2:
                mm, lo, hi = boot_mean(d)
                import scipy.stats as ss
                p = float(ss.ttest_1samp(d, 0).pvalue)
                res[f"{m}_{k}_diff"] = {"mean": mm, "lo": lo, "hi": hi, "p": p, "n": len(d)}
    for k in ("cost", "regret"):
        ps = [res[f"{m}_{k}_diff"]["p"] for m in ("brace", "stack") if f"{m}_{k}_diff" in res]
        if len(ps) == 2:
            h = ST.holm(ps)
            for m, v in zip(("brace", "stack"), h):
                res[f"{m}_{k}_diff"]["p_holm"] = float(v)
    # risk budget (H5) on the kappa grid, same rule as the main study (CVaR95 upper bound <= kappa)
    d = load_set("fu_e8")
    if not d.empty:
        pts = []
        for (r, k), g in d.groupby(["run_id", "kappa"]):
            x = g.is_hs.values
            pts.append({"run_id": r, "kappa": k, "seed": seed_of(r), "cvar95_ub": ST.cvar_upper_bound(x, 0.95, n=1000)})
        P = pd.DataFrame(pts)
        P["satisfied"] = P.cvar95_ub <= P.kappa
        P.to_csv(FU / "fu6_kappa_grid.csv", index=False)
        b = P[P.run_id.str.startswith("brace@")]
        if len(b):
            fr = b.groupby("seed").satisfied.mean()
            res["H5_brace_it60"] = {"grid_fraction_mean": float(fr.mean()), "per_seed": fr.tolist(),
                                    "pass": bool(fr.mean() >= PRE["H5"]["grid_fraction"])}
        s = P[P.run_id.str.startswith("stack@")]
        if len(s):
            res["H5_stack_it60"] = {"grid_fraction_mean": float(s.groupby("seed").satisfied.mean().mean())}
    res["H5_brace_it20"] = json.load(open(M / "e08_H5.json")).get("brace")
    return res


def main():
    FU.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, f in (("FU1", fu1), ("FU2", fu2), ("FU3", fu3), ("FU4", fu4), ("FU5", fu5), ("FU6", fu6)):
        try:
            out[name] = f()
        except Exception as e:                     # keep going: report what is missing
            out[name] = {"error": repr(e)}
        print(name, "ok" if out[name] and "error" not in out[name] else out[name])
    save_json(out, FU / "summary.json")
    return out


if __name__ == "__main__":
    main()
