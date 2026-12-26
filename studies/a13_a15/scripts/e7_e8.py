"""A13 E7 (statistical re-analysis of stored results) and E8 (simulator-replay agreement). PLAN.md.
Writes out/E7_E8.json. Stored episode files only; no new evaluation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

R = 4000
rng = np.random.default_rng(20261127)


def runs_of(method):
    return sorted(p.stem for p in (S.STUDY_EP / "rp_test").glob(f"{method}_s*.parquet"))


def replay_run_avgs(RB, methods, per_stock=False):
    """{run: {stat: [R+1] 11-set average}} and per-set {run: {set: {stat: [R+1]}}}."""
    avg, per = {}, {}
    for m in methods:
        for r in runs_of(m):
            per[r] = {}
            for name, comps in S.SETS:
                per[r][name] = RB.run_stats(comps, [S.STUDY_EP / c / f"{r}.parquet" for c in comps], per_stock)
            avg[r] = {k: np.mean([per[r][n][k] for n, _ in S.SETS], 0) for k in per[r][S.SETS[0][0]]}
    return avg, per


def main():
    res = {"R": R, "note": "replicate 0 = point estimate; intervals = percentile 95 % of replicates 1..R"}
    CONTRASTS = [("stack@qr", "twap@qrr"), ("ppo_snes@qr", "twap@qrr"), ("stack@qr", "a9_kl@qrr"),
                 ("ppo_snes@qr", "a9_kl@qrr"), ("brace@qrr", "stack@qrr"), ("brace@qrr", "a9_kl@qrr")]
    need = sorted({m for c in CONTRASTS for m in c})
    for col in ("is_hs", "is_bps"):
        RB = S.ReplayBoot(R=R, col=col)
        avg, per = replay_run_avgs(RB, need, per_stock=True)
        meth = {m: runs_of(m) for m in need}
        out = {}
        for stat in ("mean", "cvar", "cvar_stock"):
            mv = S.seed_combine({r: avg[r][stat] for r in avg}, meth, R, rng)
            for a, b in CONTRASTS:
                d = mv[a] - mv[b]
                out[f"{a} - {b} | {stat}"] = {"point": float(d[0]), "ci95": S.interval(d[1:]),
                                             "share_below0": float((d[1:] < 0).mean())}
        res[f"E7a_two_way_{col}"] = out
        # (c) White's reality check: best of the 19 BRACE-stack variants vs a9_kl / twap on the 11-set CVaR95
        allm = [f"{m}@qr" if m.startswith(("stack", "ppo_", "ens_ppo")) and m != "stack" else None for m in S.BRACE19]
        variants = {}
        for m in S.BRACE19:
            cand = [x for x in (f"{m}@qr", f"{m}@qrr") if runs_of(x)]
            variants[m] = cand[0]
        vruns = sorted({v for v in variants.values()} | {"a9_kl@qrr", "twap@qrr"})
        avg_all, _ = replay_run_avgs(RB, [v for v in vruns if v not in avg], per_stock=False)
        avg_all.update(avg)
        rc = {}
        mv = S.seed_combine({r: avg_all[r]["cvar"] for r in avg_all}, {v: runs_of(v) for v in vruns}, R, rng)
        for bench in ("a9_kl@qrr", "twap@qrr"):
            D = np.stack([mv[bench] - mv[v] for v in variants.values()])     # > 0: variant has the smaller tail
            T = D[:, 0].max()
            Tstar = (D[:, 1:] - D[:, [0]]).max(0)
            best = list(variants)[int(D[:, 0].argmax())]
            rc[bench] = {"best_variant": best, "best_gain_hs": float(T), "p_reality_check": float((Tstar >= T).mean()),
                         "n_variants_better_point": int((D[:, 0] > 0).sum()),
                         "per_variant_gain": {m: float(D[i, 0]) for i, m in enumerate(variants)}}
        res[f"E7c_reality_check_{col}"] = rc
        print(col, json.dumps(rc, indent=0)[:600], flush=True)
    # (d) A8 benchmark: Wilcoxon signed-rank over the 24 ranked simulator sets, Holm
    A8 = ["v2_test", "v2_oot", ("v2_heldout_test", "v2_heldout_oot"), "v2_nfk_5k_2m", "v2_nfk_5k_8m", "v2_nfk_10k_2m",
          "v2_nfk_10k_8m", "v2_lob12", "v2_lob12_5k_2m", "v2_lob12_5k_8m", "v2_lob12_10k_2m", "v2_lob12_10k_8m",
          "e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size", "v2_untouched_test", "v2_untouched_oot",
          "v2_iex_test", "v2_iex_oot", "v2_chix_test", "v2_crypto_test"]

    def sim_method_stat(sets, m, stat):
        comps = sets if isinstance(sets, tuple) else (sets,)
        vals = []
        for r in sorted(p.stem for p in (S.STUDY_EP / comps[0]).glob(f"{m}_s*.parquet")):
            x = np.concatenate([pd.read_parquet(S.STUDY_EP / c / f"{r}.parquet", columns=["is_hs"]).is_hs.to_numpy(np.float64)
                                for c in comps])
            vals.append(x.mean() if stat == "mean" else S.wstats(x, np.ones((1, len(x))))[1][0])
        return float(np.mean(vals)) if vals else np.nan
    others = ["stack@qr", "ac_cal@qrr", "twap@qrr", "a9_kl@qrr", "ddqn_mo@qr"]
    wil = {}
    for stat in ("mean", "cvar"):
        b = np.array([sim_method_stat(s, "brace@qrr", stat) for s in A8])
        rows = []
        for o in others:
            v = np.array([sim_method_stat(s, o, stat) for s in A8])
            ok = ~np.isnan(b) & ~np.isnan(v)
            t = ss.wilcoxon(b[ok], v[ok])
            rows.append({"vs": o, "n_sets": int(ok.sum()), "brace_lower_on": int((b[ok] < v[ok]).sum()),
                         "median_diff": float(np.median(b[ok] - v[ok])), "p": float(t.pvalue)})
        ps = np.array([r["p"] for r in rows])
        order = np.argsort(ps)
        adj = np.empty_like(ps)
        run = 0.0
        for i, j in enumerate(order):
            run = max(run, min(1.0, ps[j] * (len(ps) - i)))
            adj[j] = run
        for r, a in zip(rows, adj):
            r["p_holm"] = float(a)
        wil[stat] = rows
    res["E7d_wilcoxon_24_sets_brace_vs"] = wil
    # (e) BH over every episode set holding brace and stack@qrr: seed-bootstrap p-values of the seed-mean difference
    bh = {}
    sets = sorted(p.name for p in S.STUDY_EP.iterdir() if (p / "brace@qrr_s0.parquet").exists()
                  and (p / "stack@qrr_s0.parquet").exists())
    for stat in ("mean", "cvar"):
        rows = []
        for s in sets:
            def per_run(m):
                v = []
                for r in sorted(q.stem for q in (S.STUDY_EP / s).glob(f"{m}_s*.parquet")):
                    x = pd.read_parquet(S.STUDY_EP / s / f"{r}.parquet", columns=["is_hs"]).is_hs.to_numpy(np.float64)
                    v.append(x.mean() if stat == "mean" else S.wstats(x, np.ones((1, len(x))))[1][0])
                return np.array(v)
            a, c = per_run("brace@qrr"), per_run("stack@qrr")
            da = a[rng.integers(0, len(a), (10000, len(a)))].mean(1) - c[rng.integers(0, len(c), (10000, len(c)))].mean(1)
            p = float(min(1.0, 2 * min((da <= 0).mean(), (da >= 0).mean())))
            rows.append((s, float(a.mean() - c.mean()), p))
        ps = np.array([r[2] for r in rows])
        m = len(ps)
        o = np.argsort(ps)
        thr = 0.05 * (np.arange(1, m + 1)) / m
        passed = np.zeros(m, bool)
        k = np.where(ps[o] <= thr)[0]
        if len(k):
            passed[o[: k.max() + 1]] = True
        nominal = ps < 0.05
        bh[stat] = {"n_sets": m, "nominal_lower": int(sum(nominal & (np.array([r[1] for r in rows]) < 0))),
                    "nominal_higher": int(sum(nominal & (np.array([r[1] for r in rows]) > 0))),
                    "bh_lower": int(sum(passed & (np.array([r[1] for r in rows]) < 0))),
                    "bh_higher": int(sum(passed & (np.array([r[1] for r in rows]) > 0))),
                    "replay_sets_bh_lower": [r[0] for r, ok in zip(rows, passed) if ok and r[1] < 0 and r[0].startswith("rp_")],
                    "per_set": {r[0]: {"diff": r[1], "p": r[2]} for r in rows}}
    res["E7e_BH_brace_minus_stackqrr"] = bh
    # E8: simulator-replay agreement, 63 methods, the 11 matched pairs
    MATCH = [("rp_test", "v2_test"), ("rp_oot", "v2_oot"), (("rp_heldout_test", "rp_heldout_oot"), ("v2_heldout_test", "v2_heldout_oot")),
             ("rp_untouched_test", "v2_untouched_test"), ("rp_untouched_oot", "v2_untouched_oot"),
             ("rp_ho40_test", "v2_ho40_test"), ("rp_ho40_oot", "v2_ho40_oot"), ("rp_iex_test", "v2_iex_test"),
             ("rp_iex_oot", "v2_iex_oot"), ("rp_chix_test", "v2_chix_test"), ("rp_lob12", "v2_lob12")]
    methods = sorted({p.stem.rsplit("_s", 1)[0] for p in (S.STUDY_EP / "rp_test").glob("*.parquet")} - {"stack@qrr"})
    e8 = {}
    for col in ("is_hs", "is_bps"):
        rows = {}
        for rp, sim in MATCH:
            rc_ = rp if isinstance(rp, tuple) else (rp,)
            sc_ = sim if isinstance(sim, tuple) else (sim,)

            def mstat(comps, m, stat):
                vals = []
                for r in sorted(p.stem for p in (S.STUDY_EP / comps[0]).glob(f"{m}_s*.parquet")):
                    x = np.concatenate([pd.read_parquet(S.STUDY_EP / c / f"{r}.parquet", columns=[col])[col].to_numpy(np.float64)
                                        for c in comps])
                    vals.append(x.mean() if stat == "mean" else S.wstats(x, np.ones((1, len(x))))[1][0])
                return np.mean(vals)
            out = {}
            for stat in ("mean", "cvar"):
                a = np.array([mstat(rc_, m, stat) for m in methods])
                b = np.array([mstat(sc_, m, stat) for m in methods])
                out[stat] = {"spearman": float(ss.spearmanr(a, b)[0]), "pearson": float(ss.pearsonr(a, b)[0])}
            rows["+".join(rc_)] = out
        e8[col] = rows
    res["E8_sim_replay_agreement_63_methods"] = e8
    (S.OUT / "E7_E8.json").write_text(json.dumps(res, indent=1))
    print("wrote", S.OUT / "E7_E8.json", flush=True)


if __name__ == "__main__":
    main()
