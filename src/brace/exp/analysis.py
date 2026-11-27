"""Analyses of E4-E13 from stored episode records (results/episodes). Seed is the unit of analysis
(PDF 5F.1); every statistic is recomputed from episode-level parquet files."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from brace.exp.common import kappa_range
from brace.exp.evaluation import EP_DIR, load_set
from brace.exp.plan import ARTIFACTS, HELDOUT_FAMILIES, KAPPA_FIXED_FRACS, TEST_FAMILIES
from brace.stats import tests as ST
from brace.utils.common import CONFIGS, RESULTS, load_json, save_json

M = RESULTS / "metrics"
PREREG = yaml.safe_load(open(CONFIGS / "prereg.yaml"))


KNOWN_FAMILIES = sorted(["qrr_unbounded", "qrr_notrade", "qrr_agentflag", "sdhawkes", "hawkes", "regime", "mdqr",
                         "qrr", "gen", "knn", "abm", "qr"], key=len, reverse=True)


def parse_rid(rid):
    """'<method>@<family>[_<tag>]_s<seed>' with families that may contain underscores."""
    m = re.match(r"(?P<method>[^@]+)@(?P<rest>.+)_s(?P<seed>\d+)$", rid)
    if not m:
        return {"method": rid, "family": "", "tag": "", "seed": 0}
    rest = m.group("rest")
    fam, tag = rest, ""
    for f in KNOWN_FAMILIES:
        if rest == f or rest.startswith(f + "_"):
            fam, tag = f, rest[len(f) + 1:]
            break
    return {"method": m.group("method"), "family": fam, "tag": tag, "seed": int(m.group("seed"))}


def label(rid):
    d = parse_rid(rid)
    base = d["method"] if d["method"] != "stack" else f"stack[{d['family']}]"
    if d["method"] in ("stack",) and d["family"] == "qrr" and not d["tag"]:
        base = "BRACE-nominal"
    return base + (f" ({d['tag']})" if d["tag"] else "")


NAMES = {"twap": "TWAP", "vwap": "VWAP", "pov": "POV", "twap_l1": "TWAP-L1", "cj": "CJ placement",
         "imb": "Imbalance placement", "ac_cal": "Almgren-Chriss (cal.)", "ow": "Obizhaeva-Wang",
         "a9_kl": "KL-robust AC (A9)", "a9_amb": "Ambiguity-averse AC (A9)", "best_expert": "Best expert",
         "a11": "Param. schedule CMA-ES (A11)", "ddqn_place": "DDQN-in-QR + placement", "ddqn_mo": "DDQN-in-QR (MO)",
         "ppo_mv": "Rec. PPO mean-var", "ppo_dr": "Rec. PPO + DR", "lnac": "Logistic-normal AC",
         "a3": "Posterior ensemble (A3)", "a4": "Cross-family ensemble (A4)", "mopo": "MOPO penalty (A5)",
         "rambo": "RAMBO-style adversary", "brace_lik": "BRACE as written (lik.-only)", "brace": "BRACE revised",
         "BRACE-nominal": "BRACE stack, nominal QR-R"}


def nice(rid_or_method):
    d = parse_rid(rid_or_method) if "@" in rid_or_method else {"method": rid_or_method, "family": "qrr", "tag": ""}
    if d["method"] == "stack":
        if d["family"] == "qrr" and not d["tag"]:
            return NAMES["BRACE-nominal"]
        return f"Stack in {d['family']}" + (f" [{d['tag']}]" if d["tag"] else "")
    return NAMES.get(d["method"], d["method"]) + (f" [{d['tag']}]" if d["tag"] else "")


def per_seed(df, key="run_id", alpha=0.95, kappa=None):
    rows = []
    for rid, g in df.groupby(key):
        x = g.is_hs.values
        kap = kappa if kappa is not None else g.kappa.iloc[0]
        rows.append({"run_id": rid, **parse_rid(rid), "mean_bps": g.is_bps.mean(), "std_bps": g.is_bps.std(),
                     "mean_hs": x.mean(), "std_hs": x.std(), "cvar95_hs": ST.cvar(x, 0.95), "cvar90_hs": ST.cvar(x, 0.90),
                     "cvar95_bps": ST.cvar(g.is_bps.values, 0.95), "cvar90_bps": ST.cvar(g.is_bps.values, 0.90),
                     "completion": 100 * g.completed.mean(), "violation": float(ST.cvar(x, alpha) > kap),
                     "violation_mag": max(0.0, ST.cvar(x, alpha) - kap), "n_eps": len(g)})
    return pd.DataFrame(rows)


def group_key(r):
    return f"{r['method']}@{r['family']}" + (f"_{r['tag']}" if r["tag"] else "")


def practical(best_mean_hs):
    p = PREREG["practical_threshold"]
    return max(p["half_spread_frac"] * 1.0, p["best_mean_frac"] * abs(best_mean_hs))


# ============================================================================= E4
def e04(ref="brace@qrr"):
    df = load_set("e4")
    if df.empty:
        return None
    ps = per_seed(df)
    ps["group"] = ps.apply(group_key, axis=1)
    rows = []
    ref_s = ps[ps.group == ref]
    best = ps.groupby("group").mean_hs.mean().min()
    thr = practical(best)
    for g, x in ps.groupby("group"):
        r = {"group": g, "name": nice(g + "_s0"), "n_seeds": len(x)}
        for c in ("mean_bps", "std_bps", "cvar95_bps", "cvar90_bps", "mean_hs", "cvar95_hs", "cvar90_hs", "completion",
                  "violation", "violation_mag"):
            r[c] = x[c].mean()
            r[c + "_sd"] = x[c].std(ddof=1) if len(x) > 1 else np.nan
        m, lo, hi = ST.bootstrap_ci(x.mean_hs.values, n=5000)
        r.update({"mean_hs_ci_lo": lo, "mean_hs_ci_hi": hi})
        if g != ref and len(ref_s):
            r["diff_vs_ref_hs"] = x.mean_hs.mean() - ref_s.mean_hs.mean()
            r["welch_p"] = ST.welch(x.mean_hs, ref_s.mean_hs)[1]
            r["mw_p"] = ST.mannwhitney(x.mean_hs, ref_s.mean_hs)[1]
            r["hedges_g"] = ST.hedges_g(x.mean_hs, ref_s.mean_hs)
            ep_x = df[df.run_id.isin(x.run_id)].is_hs.values
            ep_r = df[df.run_id.isin(ref_s.run_id)].is_hs.values
            r["cliffs_delta"] = ST.cliffs_delta(ep_x, ep_r)
            r["p_improve_ref"] = ST.prob_improvement(ref_s.mean_hs.values, x.mean_hs.values)
        rows.append(r)
    T = pd.DataFrame(rows)
    mask = T.welch_p.notna()
    T.loc[mask, "welch_p_holm"] = ST.holm(T.loc[mask, "welch_p"].values)
    T["material"] = T.diff_vs_ref_hs.abs() > thr
    T["practical_threshold_hs"] = thr
    # by tick regime
    df["regime"] = np.where(df.asset.isin(["INTC", "MSFT"]), "large-tick", "small-tick")
    reg = []
    for (rg, rid), g in df.groupby(["regime", "run_id"]):
        d = parse_rid(rid)
        reg.append({"regime": rg, "group": group_key(d), "mean_bps": g.is_bps.mean(), "cvar95_bps": ST.cvar(g.is_bps.values, 0.95)})
    R = pd.DataFrame(reg).groupby(["regime", "group"]).mean().reset_index()
    M.mkdir(parents=True, exist_ok=True)
    T.sort_values("mean_hs").to_csv(M / "e04_main.csv", index=False)
    R.to_csv(M / "e04_by_regime.csv", index=False)
    ps.to_csv(M / "e04_per_seed.csv", index=False)
    return T


# ============================================================================= E5
def e05_matrix():
    rows = []
    for f in TEST_FAMILIES:
        df = load_set(f"e5_{f}")
        if df.empty:
            continue
        ps = per_seed(df)
        ps["test_family"] = f
        rows.append(ps)
    if not rows:
        return None
    A = pd.concat(rows)
    A["group"] = A.apply(group_key, axis=1)
    # oracle per test family: best (lowest mean cost) of the stack and A11 trained in that family
    oracle = {}
    for f in TEST_FAMILIES:
        c = A[(A.test_family == f) & (A.family == f) & (A.method.isin(["stack", "a11"])) & (A.tag == "")]
        if len(c):
            oracle[f] = c.groupby("group").mean_hs.mean().min()
    A["oracle_hs"] = A.test_family.map(oracle)
    A["regret_hs"] = A.mean_hs - A.oracle_hs
    A.to_csv(M / "e05_cells_per_seed.csv", index=False)
    cell = A.groupby(["group", "test_family"]).agg(regret=("regret_hs", "mean"), regret_sd=("regret_hs", "std"),
                                                   n=("regret_hs", "size"), cost=("mean_hs", "mean")).reset_index()
    cell.to_csv(M / "e05_matrix.csv", index=False)
    return A, cell


def e05_summary(ref="brace@qrr", nominal="stack@qrr"):
    out = e05_matrix()
    if out is None:
        return None
    A, cell = out
    rows = []
    E4 = pd.read_csv(M / "e04_per_seed.csv") if (M / "e04_per_seed.csv").exists() else None
    if E4 is not None:
        E4["group"] = E4.apply(group_key, axis=1)
    for g, x in A.groupby("group"):
        fam = parse_rid(g + "_s0")["family"]
        held = [f for f in HELDOUT_FAMILIES if f != fam]
        xs = x[x.test_family.isin(held)]
        per_seed_reg = xs.groupby("seed").regret_hs.mean()
        m, lo, hi = ST.bootstrap_ci(per_seed_reg.values, n=5000)
        r = {"group": g, "name": nice(g + "_s0"), "heldout_regret": m, "ci_lo": lo, "ci_hi": hi, "n_seeds": len(per_seed_reg),
             "inner_regret": x[~x.test_family.isin(HELDOUT_FAMILIES)].regret_hs.mean()}
        if E4 is not None and g in set(E4.group):
            r["nominal_cost_hs"] = E4[E4.group == g].mean_hs.mean()
        rows.append(r)
    S = pd.DataFrame(rows).sort_values("heldout_regret")
    # paired tests vs the revised method over (seed, held-out family) cells
    refx = A[A.group == ref]
    pv = []
    for g in S.group:
        if g == ref or refx.empty:
            pv.append(np.nan)
            continue
        x = A[A.group == g]
        mm = x.merge(refx, on=["seed", "test_family"], suffixes=("", "_ref"))
        mm = mm[mm.test_family.isin(HELDOUT_FAMILIES)]
        pv.append(ST.wilcoxon((mm.regret_hs - mm.regret_hs_ref).values)[1] if len(mm) > 1 else np.nan)
    S["wilcoxon_p_vs_ref"] = pv
    ok = S.wilcoxon_p_vs_ref.notna()
    S.loc[ok, "p_holm"] = ST.holm(S.loc[ok, "wilcoxon_p_vs_ref"].values)
    # BH over cells (each method x held-out family: Welch on seeds vs the reference)
    cells = []
    for (g, f), x in A[A.test_family.isin(HELDOUT_FAMILIES)].groupby(["group", "test_family"]):
        rx = refx[refx.test_family == f]
        cells.append({"group": g, "test_family": f, "p": ST.welch(x.regret_hs, rx.regret_hs)[1] if g != ref else np.nan})
    C = pd.DataFrame(cells)
    okc = C.p.notna()
    C.loc[okc, "p_bh"] = ST.bh(C.loc[okc, "p"].values)
    C.to_csv(M / "e05_cell_tests.csv", index=False)
    # H2 decision: lowest held-out regret, significant, nominal penalty inside the TOST margin
    h2 = {"ref": ref}
    if ref in set(S.group):
        h2["lowest"] = bool(S.iloc[0].group == ref)
        others = S[S.group != ref]
        h2["all_significant_holm"] = bool((others.p_holm < 0.05).all()) if "p_holm" in others else False
        if E4 is not None and nominal in set(E4.group) and ref in set(E4.group):
            a = E4[E4.group == ref].mean_hs.values
            b = E4[E4.group == nominal].mean_hs.values
            h2["nominal_penalty_hs"] = float(a.mean() - b.mean())
            h2["noninferiority_p"] = ST.noninferiority(a, b, PREREG["H2"]["tost_margin_hs"])
        h2["pass"] = bool(h2.get("lowest") and h2.get("all_significant_holm") and h2.get("noninferiority_p", 1) < 0.05)
    S.to_csv(M / "e05_summary.csv", index=False)
    save_json(h2, M / "e05_H2.json")
    return S


# ============================================================================= E6
def e06():
    sims = list(ARTIFACTS) + ["clean"]
    recs = []
    for s in sims:
        df = load_set(f"e6_{s}")
        if df.empty:
            continue
        g = df.groupby("run_id").agg(cost=("is_hs", "mean"), occ=("occupancy", "mean") if "occupancy" in df else ("is_hs", "size"))
        g["sim"] = s
        recs.append(g.reset_index())
    if not recs:
        return None
    R = pd.concat(recs)
    W = R.pivot(index="run_id", columns="sim", values="cost")
    O = R.pivot(index="run_id", columns="sim", values="occ")
    rows = []
    E5 = pd.read_csv(M / "e05_cells_per_seed.csv") if (M / "e05_cells_per_seed.csv").exists() else None
    ce = pd.read_csv(RESULTS / "e06_prior_ce.csv") if (RESULTS / "e06_prior_ce.csv").exists() else None
    held = {}
    for f in HELDOUT_FAMILIES:
        d = load_set(f"e5_{f}")
        if not d.empty:
            held[f] = d.groupby("run_id").is_hs.mean()
    oracle = E5.groupby("test_family").oracle_hs.first().to_dict() if E5 is not None else {}
    for rid in W.index:
        d = parse_rid(rid)
        art = d["tag"].replace("art_", "") if d["tag"].startswith("art_") else "clean"
        if d["method"] not in ("stack", "ppo_mv", "a11") or d["family"] != "qrr" or (d["tag"] and not d["tag"].startswith("art_")):
            continue
        train_sim = art
        drop = W.loc[rid, "clean"] - W.loc[rid, train_sim] if train_sim != "clean" else 0.0
        hc = [held[f][rid] - oracle.get(f, 0) for f in held if rid in held[f].index]
        hraw = [held[f][rid] for f in held if rid in held[f].index]
        r = {"run_id": rid, "method": d["method"], "seed": d["seed"], "artifact": art, "drop_hs": drop,
             "label": int(drop > PREREG["H7"]["exploit_label_drop_hs"]) if art != "clean" else 0,
             "sig_transfer_regret": np.mean(hc) if hc else np.nan,
             "sig_train_test_gap": (np.mean(hraw) - W.loc[rid, train_sim]) if hraw else np.nan,
             "sig_low_lik_occupancy": O.loc[rid, train_sim]}
        if ce is not None:
            c = ce[(ce.run_id == rid) & (ce.sim == train_sim)]
            r["sig_prior_divergence"] = float(c.prior_ce.iloc[0]) if len(c) else np.nan
        rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(M / "e06_policies.csv", index=False)
    sigs = [c for c in D.columns if c.startswith("sig_")]
    tr_art, ho_art = PREREG["H7"]["train_artifacts"], PREREG["H7"]["heldout_artifacts"]
    tune = D[(D.artifact.isin(tr_art)) | ((D.artifact == "clean") & (D.seed == 0))]
    test = D[(D.artifact.isin(ho_art)) | ((D.artifact == "clean") & (D.seed != 0))]
    out = []
    for s in sigs:
        for name, sub in (("all", D), ("heldout", test)):
            ok = sub[s].notna()
            auc, lo, hi = ST.auroc_delong(sub.label[ok], sub[s][ok])
            out.append({"signal": s, "subset": name, "auroc": auc, "ci_lo": lo, "ci_hi": hi, "n_pos": int(sub.label[ok].sum()),
                        "n": int(ok.sum())})
        # threshold tuned on training artifacts (Youden J), evaluated on held-out artifact types
        okt = tune[s].notna()
        cand = np.unique(tune[s][okt])
        best = (-1, None)
        for c in cand:
            pred = tune[s][okt] >= c
            y = tune.label[okt]
            sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
            spec = ((~pred) & (y == 0)).sum() / max((y == 0).sum(), 1)
            if sens + spec - 1 > best[0]:
                best = (sens + spec - 1, c)
        if best[1] is not None:
            ok = test[s].notna()
            pred = test[s][ok] >= best[1]
            y = test.label[ok]
            out[-1].update({"threshold": best[1], "sensitivity": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)),
                            "specificity": float(((~pred) & (y == 0)).sum() / max((y == 0).sum(), 1))})
    A = pd.DataFrame(out)
    A.to_csv(M / "e06_auroc.csv", index=False)
    h = A[(A.subset == "heldout")]
    save_json({"best_signal": h.sort_values("auroc").iloc[-1].signal if len(h) else None,
               "best_heldout_auroc": float(h.auroc.max()) if len(h) else np.nan,
               "pass": bool(len(h) and h.auroc.max() >= PREREG["H7"]["auroc"]),
               "n_exploiting": int(D.label.sum()), "n_policies": len(D)}, M / "e06_H7.json")
    return A


# ============================================================================= E7
def e07(ep="e7", out_dir=None, tag_map=None):
    """ep/out_dir/tag_map are for the follow-up study (FU1: corrected filter, traces in episodes/e7_fixed)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.linear_model import LogisticRegression
    rows, traces = [], {}
    out = M if out_dir is None else out_dir
    for f in sorted((EP_DIR / ep).glob("*_trace.npz")):
        rid = f.name.replace("_trace.npz", "")
        z = np.load(f)
        Z, Bel, Orc, C, SW = z["z"], z["belief"], z["oracle"], z["cost"], z["switches"]
        d = parse_rid(rid)
        if tag_map:
            d["tag"] = tag_map.get(d["tag"], d["tag"])
        B, N = Z.shape
        R = Orc.shape[-1]
        if d["tag"] == "bel_oracle":
            P = Orc
        elif Bel.shape[-1] == R and d["tag"] == "bel_switching":
            # map latent states to regimes by maximum agreement (Hungarian)
            agree = np.zeros((R, R))
            for i in range(R):
                for j in range(R):
                    agree[i, j] = (Bel[..., i] * (Z == j)).sum()
            r_, c_ = linear_sum_assignment(-agree)
            P = np.zeros_like(Bel)
            P[..., c_] = Bel[..., r_]
        elif Bel.shape[-1] > 0:
            X = Bel.reshape(B * N, -1)
            y = Z.reshape(-1)
            half = (B // 2) * N
            clf = LogisticRegression(max_iter=300).fit(X[:half], y[:half])
            P = np.zeros((B * N, R))
            P[:, clf.classes_] = clf.predict_proba(X)
            P = P.reshape(B, N, R)
        else:
            P = None
        r = {"run_id": rid, "tag": d["tag"], "seed": d["seed"], "mean_hs": C.sum(1).mean(), "cvar_hs": ST.cvar(C.sum(1), 0.95)}
        if P is not None:
            pz = np.take_along_axis(P, Z[..., None], -1)[..., 0]
            r["log_score"] = float(np.log(np.clip(pz, 1e-6, 1)).mean())
            r["brier"] = float(((P - np.eye(R)[Z]) ** 2).sum(-1).mean())
        # post-switch cost: epochs after a switch (3-epoch window)
        sw = SW > 0
        post = np.zeros_like(C, dtype=bool)
        for k in range(N):
            post[:, k] = sw[:, max(0, k - 3):k + 1].any(1)
        r["post_switch_cost_hs"] = float(C[post].mean()) if post.any() else np.nan
        r["post_switch_cvar_hs"] = ST.cvar(C[post], 0.95) if post.sum() > 20 else np.nan
        r["calm_cost_hs"] = float(C[~post].mean())
        if P is not None:
            delays = []
            for b in range(B):
                ks = np.where(sw[b])[0]
                for k in ks:
                    if k + 1 >= N:
                        continue
                    hit = np.where(P[b, k + 1:, Z[b, k + 1]] > 0.5)[0]
                    delays.append(hit[0] + 1 if len(hit) else N - k)
            r["detection_delay"] = float(np.mean(delays)) if delays else np.nan
        rows.append(r)
    if not rows:
        return None
    T = pd.DataFrame(rows)
    T.to_csv(out / "e07_per_seed.csv", index=False)
    G = T.select_dtypes("number").assign(tag=T.tag).groupby("tag").agg(["mean", "std"]).reset_index()
    G.columns = ["_".join(c).strip("_") for c in G.columns]
    G.to_csv(out / "e07_summary.csv", index=False)
    a = T[T.tag == "bel_switching"]
    b = T[T.tag == "bel_none"]
    o = T[T.tag == "bel_oracle"]
    h4 = {"post_switch_diff_vs_memory": float(a.post_switch_cost_hs.mean() - b.post_switch_cost_hs.mean()) if len(a) and len(b) else np.nan,
          "welch_p": ST.welch(a.post_switch_cost_hs, b.post_switch_cost_hs)[1] if len(a) > 1 and len(b) > 1 else np.nan,
          "logscore_gap_to_exact": float(o.log_score.mean() - a.log_score.mean()) if len(a) and len(o) else np.nan}
    h4["pass"] = bool(h4["post_switch_diff_vs_memory"] < 0 and (h4["welch_p"] < 0.05) and
                      h4["logscore_gap_to_exact"] <= PREREG["H4"]["belief_logscore_tolerance"])
    save_json(h4, out / "e07_H4.json")
    return T


# ============================================================================= E8
def e08():
    df = load_set("e8")
    if df.empty:
        return None
    rows = []
    for (rid, k), g in df.groupby(["run_id", "kappa"]):
        x = g.is_hs.values
        rows.append({"run_id": rid, **parse_rid(rid), "kappa": k, "mean_hs": x.mean(), "cvar95_hs": ST.cvar(x, 0.95),
                     "cvar95_ub": ST.cvar_upper_bound(x, 0.95, n=1000), "cvar90_hs": ST.cvar(x, 0.90)})
    T = pd.DataFrame(rows)
    T["satisfied"] = T.cvar95_ub <= T.kappa
    T.to_csv(M / "e08_points.csv", index=False)
    kc = T[(T.method == "brace") & (T.tag == "")]
    res = {}
    for nm, sub in (("brace", kc), ("nominal", T[(T.method == "stack") & (T.tag == "")])):
        if len(sub):
            frac = sub.groupby("seed").satisfied.mean()
            res[nm] = {"grid_fraction_mean": float(frac.mean()), "per_seed": frac.tolist()}

    def hv(points, ref):
        pts = sorted(points)
        h, prev_y = 0.0, ref[1]
        for x, y in pts:
            if x < ref[0] and y < prev_y:
                h += (ref[0] - x) * (prev_y - y)
                prev_y = y
        return h
    allp = T[["cvar95_hs", "mean_hs"]].values
    ref = (allp[:, 0].max() * 1.05, allp[:, 1].max() * 1.05)
    hvs = {}
    for g, sub in T.groupby(T.apply(lambda r: r["method"] + (("_" + r["tag"]) if r["tag"] and not r["tag"].startswith("kappa") else ""), axis=1)):
        per = [hv(list(zip(s.cvar95_hs, s.mean_hs)), ref) for _, s in sub.groupby("seed")]
        hvs[g] = {"mean": float(np.mean(per)), "per_seed": per}
    res["hypervolume"] = hvs
    res["H5_pass"] = bool(res.get("brace", {}).get("grid_fraction_mean", 0) >= PREREG["H5"]["grid_fraction"])
    save_json(res, M / "e08_H5.json")
    return T


# ============================================================================= E9
def e09(axes=("assets", "horizon", "size", "hivol", "crypto")):
    rows = []
    for ax in axes:
        df = load_set(f"e9_{ax}")
        if df.empty:
            continue
        ps = per_seed(df)
        ps["group"] = ps.apply(group_key, axis=1)
        orc = ps.groupby("group").mean_hs.mean().min()
        for _, r in ps.iterrows():
            rows.append({"axis": ax, "group": r.group, "seed": r.seed, "mean_hs": r.mean_hs, "regret_hs": r.mean_hs - orc,
                         "cvar95_hs": r.cvar95_hs, "mean_bps": r.mean_bps})
    if not rows:
        return None
    T = pd.DataFrame(rows)
    S = []
    for (ax, g), x in T.groupby(["axis", "group"]):
        m, lo, hi = ST.bootstrap_ci(x.regret_hs.values, n=5000)
        S.append({"axis": ax, "group": g, "name": nice(g + "_s0"), "regret": m, "ci_lo": lo, "ci_hi": hi,
                  "below_threshold": bool(hi <= PREREG["H6"]["regret_threshold_hs"]), "mean_bps": x.mean_bps.mean()})
    S = pd.DataFrame(S)
    S.to_csv(M / "e09_generalisation.csv", index=False)
    b = S[S.group == "brace@qrr"]
    save_json({"axes_pass": dict(zip(b.axis, b.below_threshold)), "pass": bool(len(b) and b.below_threshold.all())},
              M / "e09_H6.json")
    return S


# ============================================================================= E10
def e10(kr=None):
    kr = kr or kappa_range()
    best_exp = min(v["mean_hs"] for v in kr["experts"].values())
    hist_dir = RESULTS / "runs" / "train_hist"
    curves, rows = [], []
    for tag, nm in (("", "residual b=2"), ("bpi0.5", "residual b=0.5"), ("bpi1.0", "residual b=1"),
                    ("bpi4.0", "residual b=4"), ("scratch", "from scratch"), ("kl", "KL-regularised prior")):
        for s in (0, 1, 2):
            rid = f"stack@qrr{('_' + tag) if tag else ''}_s{s}"
            p = hist_dir / f"{rid}.json"
            if not p.exists():
                continue
            h = load_json(p)["history"]
            y = np.array([r["mean_hs"] for r in h])
            sm = pd.Series(y).rolling(3, min_periods=1).mean().values
            hit = np.where(sm <= best_exp)[0]
            steps = (hit[0] + 1) if len(hit) else np.nan
            rows.append({"variant": nm, "tag": tag, "seed": s, "iters_to_target": steps, "final_train_hs": y[-3:].mean()})
            for i, v in enumerate(y):
                curves.append({"variant": nm, "seed": s, "iteration": i, "mean_hs": v})
    if not rows:
        return None
    R = pd.DataFrame(rows)
    C = pd.DataFrame(curves)
    C.to_csv(M / "e10_curves.csv", index=False)
    E4 = load_set("e4")
    summ = []
    for nm, x in R.groupby("variant"):
        it = x.iters_to_target.fillna(np.inf).values
        r = {"variant": nm, "iqm_iters": ST.iqm(np.where(np.isfinite(it), it, 99)), "frac_reached": float(np.isfinite(it).mean())}
        tag = x.tag.iloc[0]
        rids = [f"stack@qrr{('_' + tag) if tag else ''}_s{s}" for s in x.seed]
        if not E4.empty:
            sub = E4[E4.run_id.isin(rids)]
            be = E4[E4.run_id.str.startswith("best_expert@")]
            if len(sub) and len(be):
                a = sub.groupby("run_id").is_hs.mean().values
                r["eval_mean_hs"] = float(a.mean())
                r["noninf_p_vs_best_expert"] = ST.noninferiority(sub.is_hs.values, be.is_hs.values, PREREG["H3"]["noninferiority_margin_hs"])
        summ.append(r)
    S = pd.DataFrame(summ)
    sc = R[R.tag == "scratch"].iters_to_target.fillna(99).values
    rb = R[R.tag == ""].iters_to_target.fillna(99).values
    if len(sc) and len(rb):
        S.loc[S.variant == "residual b=2", "p_improve_vs_scratch"] = ST.prob_improvement(rb, sc)
    S["best_expert_mean_hs"] = best_exp
    S.to_csv(M / "e10_summary.csv", index=False)
    return S


# ============================================================================= E11
ABLATIONS = [("AB-S1", "QR only (no residual)", "stack@qr", "stack@qrr"),
             ("AB-S2", "Unbounded residual (b=8)", "stack@qrr_unbounded", "stack@qrr"),
             ("AB-S3", "Residual without trade inputs", "stack@qrr_notrade", "stack@qrr"),
             ("AB-S4", "Residual with explicit agent flag", "stack@qrr_agentflag", "stack@qrr"),
             ("AB-S5", "No adversary (nominal training)", "stack@qrr", "brace@qrr"),
             ("AB-S6", "Likelihood-only adversary", "brace_lik@qrr", "brace@qrr"),
             ("AB-S7", "Knowledge-only adversary", "brace_know@qrr", "brace@qrr"),
             ("AB-S8a", "Adversary -> posterior ensemble (A3)", "a3@qrr", "brace@qrr"),
             ("AB-S8b", "Adversary -> family ensemble (A4)", "a4@qrr", "brace@qrr"),
             ("AB-S9", "Adversary maximises mean", "brace_mean@qrr", "brace@qrr"),
             ("AB-P1", "No prior (from scratch)", "stack@qrr_scratch", "stack@qrr"),
             ("AB-P2", "Prior only (b_pi=0)", "prior", "stack@qrr"),
             ("AB-P3", "KL-regularised prior", "stack@qrr_kl", "stack@qrr"),
             ("AB-P4a", "No belief", "stack@qrr_bel_none", "stack@qrr"),
             ("AB-P4b", "VariBAD belief (no switching prior)", "stack@qrr_bel_varibad", "stack@qrr"),
             ("AB-P5a", "Symmetric critic (history only)", "stack@qrr_critic_sym", "stack@qrr"),
             ("AB-P5b", "State-only privileged critic", "stack@qrr_critic_state", "stack@qrr"),
             ("AB-P6a", "Reward-shaped risk (no Lagrangian)", "stack@qrr_shaped", "stack@qrr"),
             ("AB-P6b", "No CVaR state augmentation", "stack@qrr_noaug", "stack@qrr"),
             ("AB-A2", "Action set without deep limit levels", "stack@qrr_nodeep", "stack@qrr")]


def e11():
    E4 = load_set("e4")
    if E4.empty:
        return None
    E5 = pd.read_csv(M / "e05_cells_per_seed.csv") if (M / "e05_cells_per_seed.csv").exists() else None

    def seeds_of(prefix, D, col="is_hs"):
        if prefix == "prior":
            sub = D[D.run_id == "prior"]
            return sub.groupby("run_id")[col].mean().values, sub.groupby("run_id")[col].apply(lambda x: ST.cvar(x.values, 0.95)).values
        sub = D[D.run_id.str.match(re.escape(prefix) + r"_s\d+$")]
        g = sub.groupby("run_id")[col]
        return g.mean().values, g.apply(lambda x: ST.cvar(x.values, 0.95)).values

    def held(prefix):
        if E5 is None or prefix == "prior":
            return np.array([])
        d = E5[(E5.group == prefix) & (E5.test_family.isin(HELDOUT_FAMILIES))]
        return d.groupby("seed").regret_hs.mean().values

    rows = []
    for aid, desc, abl, ref in ABLATIONS:
        am, ac = seeds_of(abl, E4)
        rm, rc = seeds_of(ref, E4)
        ah, rh = held(abl), held(ref)
        r = {"id": aid, "change": desc, "ablation": abl, "reference": ref, "n_abl": len(am), "n_ref": len(rm)}
        for nm, a, b in (("mean_hs", am, rm), ("cvar95_hs", ac, rc), ("heldout_regret_hs", ah, rh)):
            if len(a) and len(b):
                r[f"d_{nm}"] = a.mean() - b.mean()
                # CI of the difference by bootstrapping seeds of both arms
                rng = np.random.default_rng(0)
                bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
                r[f"d_{nm}_lo"], r[f"d_{nm}_hi"] = np.percentile(bs, [2.5, 97.5])
                r[f"p_{nm}"] = ST.welch(a, b)[1]
        rows.append(r)
    T = pd.DataFrame(rows)
    for nm in ("mean_hs", "cvar95_hs", "heldout_regret_hs"):
        c = f"p_{nm}"
        if c in T:
            ok = T[c].notna()
            T.loc[ok, c + "_holm"] = ST.holm(T.loc[ok, c].values)
    thr = practical(E4.groupby("run_id").is_hs.mean().min())
    T["component_justified"] = False
    for nm in ("mean_hs", "cvar95_hs", "heldout_regret_hs"):
        if f"d_{nm}" in T and f"p_{nm}_holm" in T:
            T["component_justified"] |= (T[f"d_{nm}"] > thr) & (T[f"p_{nm}_holm"] < 0.05)
    T.to_csv(M / "e11_ablations.csv", index=False)
    return T


# ============================================================================= E12
def e12():
    base_rid = "brace@qrr_s0"
    V = load_set("e12_val")
    if V.empty:
        return None
    b = V[V.run_id == base_rid]
    rows = []
    for rid, g in V.groupby("run_id"):
        d = parse_rid(rid)
        if not d["tag"].startswith("sens_") and rid != base_rid:
            continue
        rows.append({"run_id": rid, "param": d["tag"].replace("sens_", "") or "base", "mean_hs": g.is_hs.mean(),
                     "cvar95_hs": ST.cvar(g.is_hs.values, 0.95),
                     "d_mean_hs": g.is_hs.mean() - b.is_hs.mean() if len(b) else np.nan,
                     "d_cvar_hs": ST.cvar(g.is_hs.values, 0.95) - ST.cvar(b.is_hs.values, 0.95) if len(b) else np.nan})
    for m in ("never", "always"):
        c = load_set(f"e12_cancel_{m}")
        c = c[c.run_id == base_rid]
        if len(c) and len(b):
            rows.append({"run_id": base_rid, "param": f"cancel_{m}", "mean_hs": c.is_hs.mean(),
                         "cvar95_hs": ST.cvar(c.is_hs.values, 0.95), "d_mean_hs": c.is_hs.mean() - b.is_hs.mean(),
                         "d_cvar_hs": ST.cvar(c.is_hs.values, 0.95) - ST.cvar(b.is_hs.values, 0.95)})
    T = pd.DataFrame(rows)
    thr = practical(b.is_hs.mean() if len(b) else 1.0)
    T["flag"] = (T.d_mean_hs.abs() > thr) | (T.d_cvar_hs.abs() > thr)
    T.to_csv(M / "e12_oat.csv", index=False)
    return T


# ============================================================================= E13
def e13(groups=None):
    sets = sorted(p.name for p in EP_DIR.glob("e13_*"))
    rows = []
    for s in sets:
        df = load_set(s)
        if df.empty:
            continue
        for rid, g in df.groupby("run_id"):
            d = parse_rid(rid)
            rows.append({"perturbation": s.replace("e13_", ""), "group": group_key(d), "seed": d["seed"],
                         "mean_hs": g.is_hs.mean(), "cvar95_hs": ST.cvar(g.is_hs.values, 0.95)})
    T = pd.DataFrame(rows)
    if T.empty:
        return None
    base = T[T.perturbation == "base"].groupby("group")[["mean_hs", "cvar95_hs"]].mean()
    T["d_mean_hs"] = T.apply(lambda r: r.mean_hs - base.loc[r.group, "mean_hs"] if r.group in base.index else np.nan, axis=1)
    T.to_csv(M / "e13_robustness.csv", index=False)
    post = []
    for f in sorted((RESULTS / "e13").glob("posthoc_*.json")):
        j = load_json(f)
        post.append({k: j[k] for k in ("run_id", "variant", "harm_hs", "nominal_hs", "adv_hs", "nominal_cvar", "adv_cvar")}
                    | {"ll_drop_mean": float(np.mean(j["ll_drop"]))})
    if post:
        pd.DataFrame(post).to_csv(M / "e13_posthoc.csv", index=False)
    return T
