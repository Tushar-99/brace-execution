"""BRACE v2 extension report (configs/v2_prereg.yaml, amendments A6-A8): every method of the codebase on the standard
benchmarks, descriptive only. Called from brace.v2report.build.main; also runs alone:

  BRACE_ROOT=<full_implementation> python -m brace.v2report.extension
Tables TX*.csv/.tex and figures FX*.png/.pdf next to the registered ones (results/v2/), section appended to RESULTS.md
by build.main. Missing results are reported as missing, never filled in.

A8 summary: 24 benchmark sets; per set every method's mean over seeds of the per-seed mean cost and CVaR95 (hs); ranks
per set (1 = cheapest, ties averaged); average rank, Friedman test and Nemenyi critical difference (Demsar 2006) over
the methods with results on all 24 sets; position of BRACE (method brace) on every set. A7: simulator assets with
calibration loss > 1 are flagged, market summaries over all assets and over assets with loss <= 1.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from brace.utils.common import CODE_ROOT, RESULTS, load_config
from brace.v2report import build as B
from brace.v2report import stats as S

GROUPS = ["Schedule", "Deep RL", "Robust RL", "Evolution", "Hybrid", "Seed ensemble", "BRACE"]
GCOL = dict(zip(GROUPS, B.PALETTE))                       # fixed order (dataviz: never cycled, follows the entity)
GMARK = dict(zip(GROUPS, ["o", "s", "^", "D", "v", "P", "*"]))  # secondary encoding: identity never colour-alone
CORE_GROUP = {"ac_cal": "Schedule", "ac_lo": "Schedule", "ac_lo_imb": "Schedule", "ac_budget": "Schedule", "twap": "Schedule",
              "twap_l1": "Schedule", "vwap": "Schedule", "best_expert": "Schedule", "stack": "Deep RL",
              "stack_dr": "Robust RL", "es": "Evolution", "ppo_es": "Hybrid", "ac_cem": "Hybrid", "ddqn_place": "Deep RL",
              "a4": "Robust RL", "brace": "BRACE"}
EXT = {"pov": ("POV (percentage of volume)", "Schedule"), "cj": ("CJ placement (TWAP, limit orders)", "Schedule"),
       "imb": ("Imbalance placement (TWAP)", "Schedule"), "ow": ("Obizhaeva-Wang", "Schedule"),
       "a9_kl": ("KL-robust AC (A9)", "Schedule"), "a9_amb": ("Ambiguity-averse AC (A9)", "Schedule"),
       "a2c": ("A2C", "Deep RL"), "lnac": ("Logistic-normal actor-critic", "Deep RL"),
       "ddqn_mo": ("Double DQN (market orders)", "Deep RL"), "ppo_mv": ("Recurrent PPO, mean-variance", "Deep RL"),
       "ppo_dr": ("Recurrent PPO + domain randomisation", "Robust RL"), "a3": ("Posterior ensemble (A3)", "Robust RL"),
       "rambo": ("RAMBO-style adversary", "Robust RL"), "mopo": ("MOPO penalty (A5)", "Robust RL"),
       "a11": ("Adaptive AC, CMA-ES schedule (A11)", "Evolution"), "cma": ("Separable CMA-ES", "Evolution"),
       "cem": ("Cross-entropy method", "Evolution"), "ga": ("Genetic algorithm", "Evolution"), "ars": ("ARS", "Evolution"),
       "snes": ("SNES", "Evolution"), "a4_es": ("Cross-simulator ensemble + OpenAI-ES", "Hybrid"),
       "ens_a2c_ga": ("Seed ensemble: A2C + GA", "Seed ensemble"),
       "ens_ppo_cma": ("Seed ensemble: PPO + CMA-ES", "Seed ensemble"),
       "brace_lik": ("BRACE ablation: likelihood constraint only", "BRACE"),
       "brace_know": ("BRACE ablation: impact + round-trip only", "BRACE"),
       "brace_mean": ("BRACE ablation: adversary on mean cost", "BRACE"),
       "brace_es": ("BRACE + OpenAI-ES", "BRACE")}
for _b, _bl in (("ppo", "PPO"), ("a2c", "A2C"), ("dqn", "Double DQN"), ("ac", "AC")):
    for _a, _al in (("es", "OpenAI-ES"), ("cma", "separable CMA-ES"), ("cem", "CEM"), ("ga", "GA"), ("ars", "ARS"),
                    ("snes", "SNES")):
        EXT.setdefault(f"{_b}_{_a}", (f"{_bl} + {_al}", "Hybrid"))
ALL = {m: (B.METHODS[m][0], CORE_GROUP[m]) for m in B.METHODS}
ALL.update({m: v for m, v in EXT.items() if m not in ALL})
HIGHLIGHT = {"brace": "BRACE", "ac_cal": "AC", "stack": "PPO"}

# A8: the 24 benchmark sets, in this order (label, pooled eval sets, block)
NFK = [(f"NFK {s}k sh, {h} min", [f"v2_nfk_{s}k_{h}m"], "NFK 2006 grid") for s in (5, 10) for h in (2, 8)]
LOB = [("LOBSTER 2012, task mix", ["v2_lob12"], "LOBSTER 2012")] + \
      [(f"LOBSTER {s}k sh, {h} min", [f"v2_lob12_{s}k_{h}m"], "LOBSTER 2012") for s in (5, 10) for h in (2, 8)]
BENCH = ([(B.SET_LABEL[k], v, "Primary") for k, v in B.SETS_PRIMARY.items()] + NFK + LOB +
         [("Unseen: KNN", ["e5_knn"], "Unseen simulator"), ("Unseen: agent-based", ["e5_abm"], "Unseen simulator"),
          ("Unseen: generative", ["e5_gen"], "Unseen simulator"), ("Shift: high volatility", ["e9_hivol"], "Shift"),
          ("Shift: longer horizon", ["e9_horizon"], "Shift"), ("Shift: larger order", ["e9_size"], "Shift"),
          ("Untouched stocks, test", ["v2_untouched_test"], "Market"), ("Untouched stocks, later", ["v2_untouched_oot"], "Market"),
          ("IEX, test", ["v2_iex_test"], "Market"), ("IEX, later", ["v2_iex_oot"], "Market"),
          ("CHI-X Canada", ["v2_chix_test"], "Market"), ("Crypto venues", ["v2_crypto_test"], "Market")])
assert len(BENCH) == 24
MARKETS = ["v2_untouched_test", "v2_untouched_oot", "v2_iex_test", "v2_iex_oot", "v2_chix_test", "v2_crypto_test",
           "v2_lob12"] + [f"v2_lob12_{s}k_{h}m" for s in (5, 10) for h in (2, 8)]
FLAG = 1.0


def lab(m):
    return ALL.get(m, (m, "Deep RL"))[0]


def grp(m):
    return ALL.get(m, (m, "Deep RL"))[1]


# ------------------------------------------------------------------ score matrices
def scores():
    """{measure: DataFrame benchmarks x methods} of seed-averaged mean cost / CVaR95 (hs), and seeds per cell."""
    out = {"mean": {}, "cvar": {}, "bps": {}, "seeds": {}}
    for name, sets, _ in BENCH:
        df = B.sets_df(sets)
        if not len(df):
            continue
        for m in sorted(df.method.unique()):
            xm = B.seed_vals(df, m, "mean")
            out["mean"].setdefault(name, {})[m] = float(xm.mean())
            out["cvar"].setdefault(name, {})[m] = float(B.seed_vals(df, m, "cvar").mean())
            out["bps"].setdefault(name, {})[m] = float(B.seed_vals(df, m, "mean", "is_bps").mean())
            out["seeds"].setdefault(name, {})[m] = int(len(xm))
    order = [b[0] for b in BENCH]
    return {k: pd.DataFrame(v).T.reindex([o for o in order if o in v]) for k, v in out.items()}


def rank_summary(sc):
    """Average ranks (A8), Friedman test and Nemenyi critical difference, for both measures."""
    res, rows = {}, {}
    for meas in ("mean", "cvar"):
        M = sc[meas]
        if not len(M):
            continue
        R = M.rank(axis=1, method="average")                  # per set, over the methods evaluated on it
        complete = [m for m in M.columns if M[m].notna().sum() == len(BENCH)] if len(M) == len(BENCH) else []
        info = {"n_sets": int(len(M)), "complete_methods": len(complete)}
        if len(complete) >= 3:
            Rc = M[complete].rank(axis=1, method="average")     # ranks among the complete block only
            avg = Rc.mean().sort_values()
            k, n = len(complete), len(BENCH)
            chi = sps.friedmanchisquare(*[M[c].values for c in complete])
            q = float(sps.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2))
            info.update({"k": k, "friedman_chi2": float(chi.statistic), "friedman_p": float(chi.pvalue),
                         "nemenyi_q": q, "cd": q * math.sqrt(k * (k + 1) / (6 * n)), "avg_rank": avg.to_dict()})
        else:
            avg = R.mean().sort_values()
            info["avg_rank_partial"] = avg.to_dict()
        res[meas] = info
        for m in M.columns:
            r = rows.setdefault(m, {"Method": lab(m), "Group": grp(m), "method": m})
            r[f"Avg rank, {'mean cost' if meas == 'mean' else 'CVaR95'}"] = round(float(avg[m]), 2) if m in avg else np.nan
            if meas == "mean":
                r["Sets with results"] = int(M[m].notna().sum())
                r["Sets ranked 1st"] = int((R[m] == 1).sum())
                r["Sets in top 5"] = int((R[m] <= 5).sum())
                miss = [b for b in [x[0] for x in BENCH] if b not in M.index or pd.isna(M.at[b, m])]
                r["Missing sets"] = "; ".join(miss) if len(miss) < len(BENCH) else "all"
    t = pd.DataFrame(rows.values())
    if len(t):
        t = t.sort_values([c for c in t.columns if c.startswith("Avg rank, mean")] + ["Method"], na_position="last")
    return t, res


def brace_position(sc):
    rows = []
    for name, sets, block in BENCH:
        if name not in sc["mean"].index:
            rows.append({"Benchmark": name, "Block": block, "BRACE (hs)": "missing"})
            continue
        mrow, crow = sc["mean"].loc[name].dropna(), sc["cvar"].loc[name].dropna()
        r = {"Benchmark": name, "Block": block, "Methods": len(mrow)}
        if "brace" not in mrow:
            r["BRACE (hs)"] = "missing"
            rows.append(r)
            continue
        best = mrow.idxmin()
        r.update({"BRACE (hs)": B.fmt(mrow["brace"]), "BRACE rank, mean": f"{mrow.rank()['brace']:g}/{len(mrow)}",
                  "BRACE rank, CVaR95": f"{crow.rank()['brace']:g}/{len(crow)}",
                  "Cheapest method": f"{lab(best)} ({mrow[best]:.2f})"})
        df = B.sets_df(sets)
        xb = B.seed_vals(df, "brace", "mean")
        for ref, col in (("ac_cal", "BRACE - AC [95% CI]"), ("stack", "BRACE - PPO [95% CI]")):
            xr = B.seed_vals(df, ref, "mean")
            if len(xb) and len(xr):
                d, lo, hi = S.boot_diff(xb, xr)
                r[col] = f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                B.NUM.setdefault("extension", {}).setdefault("brace_position", {}).setdefault(name, {})[ref] = [d, lo, hi]
        rows.append(r)
    return pd.DataFrame(rows).fillna("")


def methods_table(sc):
    tr = {}
    for f in sorted((RESULTS / "runs" / "train_hist").glob("*.json")) if (RESULTS / "runs" / "train_hist").exists() else []:
        tr.setdefault(f.stem.split("@")[0], []).append(f.stem)
    rows = []
    for g in GROUPS:
        for m in [m for m in ALL if grp(m) == g]:
            n = int(sc["mean"][m].notna().sum()) if len(sc["mean"]) and m in sc["mean"] else 0
            rows.append({"Method": lab(m), "Group": g, "Key": m, "Trained runs": len(tr.get(m, [])),
                         "Benchmark sets with results": f"{n}/{len(BENCH)}"})
    return pd.DataFrame(rows)


def grid_table(sc, names, fname, caption):
    rows = []
    for g in GROUPS:
        for m in [m for m in ALL if grp(m) == g]:
            r = {"Method": lab(m), "Group": g}
            for n in names:
                if n in sc["bps"].index and m in sc["bps"] and not pd.isna(sc["bps"].at[n, m]):
                    rk = sc["mean"].loc[n].dropna().rank()
                    r[f"{n}: bps"] = B.fmt(sc["bps"].at[n, m])
                    r[f"{n}: CVaR95 hs"] = B.fmt(sc["cvar"].at[n, m])
                    r[f"{n}: rank"] = f"{int(rk[m])}/{len(rk)}"
                else:
                    r[f"{n}: bps"] = ""
            rows.append(r)
    t = pd.DataFrame(rows).fillna("")
    return B.save_table(t, fname, caption)


def all_primary(sc):
    rows = []
    for g in GROUPS:
        for m in [m for m in ALL if grp(m) == g]:
            r = {"Method": lab(m), "Group": g}
            for key, names in B.SETS_PRIMARY.items():
                df = B.sets_df(names)
                xm, xc = B.seed_vals(df, m, "mean"), B.seed_vals(df, m, "cvar")
                if not len(xm):
                    continue
                lbl = B.SET_LABEL[key]
                if len(xm) > 1:
                    _, lo, hi = S.boot_diff(xm, [0.0])
                    r[f"{lbl}: cost"] = f"{xm.mean():.2f} [{lo:.2f}, {hi:.2f}]"
                else:
                    r[f"{lbl}: cost"] = f"{xm.mean():.2f}"
                r[f"{lbl}: CVaR95"] = f"{xc.mean():.2f}"
                rk = sc["mean"].loc[lbl].dropna().rank() if lbl in sc["mean"].index else pd.Series(dtype=float)
                if m in rk:
                    r[f"{lbl}: rank"] = f"{int(rk[m])}/{len(rk)}"
            rows.append(r)
    return pd.DataFrame(rows).fillna("")


# ------------------------------------------------------------------ A7: calibration quality and flagged assets
def calib_losses():
    """{params name: {asset: loss}} from every theta_fit_<params>.json (study results and the markets' own)."""
    out = {}
    roots = [RESULTS / "calibration"] + sorted((CODE_ROOT / "markets").glob("*/results/calibration")) + \
        sorted((RESULTS.parent / "markets").glob("*/results/calibration"))
    for r in roots:
        for f in sorted(r.glob("theta_fit_*.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            out[f.stem[len("theta_fit_"):]] = {a: float(v["loss"]) for a, v in d.items() if isinstance(v, dict) and "loss" in v}
    return out


def calib_table(losses):
    rows = []
    for p in sorted(losses):
        v = losses[p]
        if not v:
            continue
        bad = {a: x for a, x in v.items() if x > FLAG}
        rows.append({"Simulator (params)": p, "Assets": len(v), "Median loss": f"{np.median(list(v.values())):.2f}",
                     "Max loss": f"{max(v.values()):.2f}", f"Assets with loss > {FLAG:g}": len(bad),
                     "Flagged assets (loss)": ", ".join(f"{a} ({x:.2f})" for a, x in sorted(bad.items(), key=lambda t: -t[1]))})
    B.NUM.setdefault("extension", {})["calibration_flags"] = {p: {a: x for a, x in v.items() if x > FLAG} for p, v in losses.items()}
    return B.save_table(pd.DataFrame(rows), "TX7_calibration_quality",
                        "Calibration loss of every simulator asset (price-move variance and mean best-queue size against "
                        "the real days; 0 = exact). Assets with loss above 1 are flagged (amendment A7).")


def flagged_markets(losses, cfg):
    from brace.exp.evaluation import eval_sets
    ES = eval_sets(cfg)
    cols, rows = [], {}
    for n in MARKETS:
        df = B.load(n)
        if not len(df) or n not in ES:
            continue
        bad = {a for a, x in losses.get(ES[n]["params"], {}).items() if x > FLAG}
        good = df[~df.asset.isin(bad)] if "asset" in df else df
        cols.append(n)
        for m in sorted(df.method.unique()):
            r = rows.setdefault(m, {"Method": lab(m), "Group": grp(m)})
            r[f"{n}: all assets"] = B.fmt(B.seed_vals(df, m, "mean").mean())
            r[f"{n}: loss <= 1"] = B.fmt(B.seed_vals(good, m, "mean").mean()) if len(good) else "no asset"
        B.NUM.setdefault("extension", {}).setdefault("market_flagged_assets", {})[n] = sorted(bad)
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows.values())
    t["_g"] = t.Group.map(GROUPS.index)
    t = t.sort_values(["_g", "Method"]).drop(columns="_g").fillna("")
    return B.save_table(t, "TX8_markets_flagged", "Mean cost (hs) on the evaluation-only markets over all assets and over "
                        "the assets whose simulator calibration loss is at most 1 (amendment A7).")


def risk_budget_all():
    df = B.load("e8")
    if not len(df):
        return pd.DataFrame()
    rows = []
    for m in sorted(df.method.unique(), key=lambda m: (GROUPS.index(grp(m)), lab(m))):
        shares = []
        for s, g in df[df.method == m].groupby("seed"):
            met = []
            for k, gk in g.groupby("kappa"):
                v = gk.is_hs.values
                rng = np.random.default_rng(0)
                ub = np.percentile([S.cvar(v[rng.integers(0, len(v), len(v))]) for _ in range(300)], 97.5)
                met.append(ub <= k)
            shares.append(100 * np.mean(met))
        rows.append({"Method": lab(m), "Group": grp(m), "Seeds": len(shares), "Budget levels met (%)": f"{np.mean(shares):.0f}"})
    return B.save_table(pd.DataFrame(rows), "TX9_risk_budget_all", "Risk-budget control of every method evaluated on the "
                        "e8 grid: share of the 10 budget levels at which the 95% upper bound of the realised CVaR95 stays "
                        "within the budget (methods without a budget input do not adapt to it).")


def other_sets(names, labels, fname, caption):
    rows = []
    for g in GROUPS:
        for m in [m for m in ALL if grp(m) == g]:
            r = {"Method": lab(m), "Group": g}
            for n, l in zip(names, labels):
                x = B.seed_vals(B.sets_df([n]), m, "mean")
                r[l] = B.fmt(x.mean()) if len(x) else ""
            rows.append(r)
    t = pd.DataFrame(rows)
    t = t[t[labels].ne("").any(axis=1)] if len(t) else t
    return B.save_table(t, fname, caption)


# ------------------------------------------------------------------ figures
def _short(name):
    return name.replace("Later test (May-Jun 2026)", "Later test").replace("Test (8-12 Dec 2025)", "Test")


def fig_ranks(sc, res):
    plt = B._plt()
    if "mean" not in res or "avg_rank" not in res["mean"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, max(4.5, 0.19 * res["mean"]["k"] + 1.2)), sharey=True)
    order = list(res["mean"]["avg_rank"])                     # best (lowest average rank) at the top
    y = {m: i for i, m in enumerate(order)}
    for ax, meas, title in ((axes[0], "mean", "Mean cost"), (axes[1], "cvar", "CVaR95 (tail cost)")):
        if meas not in res or "avg_rank" not in res[meas]:
            continue
        av, cd = res[meas]["avg_rank"], res[meas]["cd"]
        for m in order:
            ax.plot(av[m], y[m], GMARK[grp(m)], color=GCOL[grp(m)], ms=6 if m not in HIGHLIGHT else 9, mec="white", mew=0.8)
        best = min(av.values())
        ax.axvspan(best, best + cd, color="#e5e4df", zorder=0, lw=0)
        ax.text(best + cd, -1.2, f"critical difference {cd:.1f}", fontsize=7, color="#5c5b56", ha="right")
        ax.set_title(f"{title}: Friedman p = {B.fmt_p(res[meas]['friedman_p'])}", fontsize=9)
        ax.set_xlabel(f"Average rank over {len(BENCH)} benchmark sets (1 = cheapest)")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([lab(m) for m in order], fontsize=6.5)
    for t, m in zip(axes[0].get_yticklabels(), order):
        if m in HIGHLIGHT:
            t.set_fontweight("bold")
    axes[0].set_ylim(len(order) - 0.4, -1.6)
    hs = [plt.Line2D([], [], ls="", marker=GMARK[g], color=GCOL[g], ms=6, label=g) for g in GROUPS]
    fig.legend(handles=hs, fontsize=7, loc="upper center", ncol=len(GROUPS), bbox_to_anchor=(0.55, 0.0))
    B._save(fig, "FX2_average_ranks")
    plt.close(fig)


def fig_rank_heatmap(sc, res):
    plt = B._plt()
    M = sc["mean"]
    if not len(M):
        return
    order = list(res.get("mean", {}).get("avg_rank", {})) or list(M.rank(axis=1).mean().sort_values().index)
    R = M.rank(axis=1)[order].T
    fig, ax = plt.subplots(figsize=(0.32 * len(M) + 3.4, 0.17 * len(order) + 1.6))
    im = ax.imshow(R.values, aspect="auto", cmap="Blues_r", vmin=1, vmax=max(2, M.shape[1]))
    ax.set_xticks(range(len(M)))
    ax.set_xticklabels([_short(c) for c in M.index], rotation=60, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([lab(m) for m in order], fontsize=6)
    for t, m in zip(ax.get_yticklabels(), order):
        if m in HIGHLIGHT:
            t.set_fontweight("bold")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Rank by mean cost (1 = cheapest; blank = not evaluated)", fontsize=7)
    B._save(fig, "FX1_rank_heatmap")
    plt.close(fig)


def fig_strips(sc, names, fname, title):
    plt = B._plt()
    have = [n for n in names if n in sc["bps"].index]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(2.5 * len(have) + 1.4, 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, have):
        row = sc["bps"].loc[n].dropna()
        for m, v in row.items():
            g = grp(m)
            ax.plot(v, GROUPS.index(g), GMARK[g], color=GCOL[g], ms=5 if m not in HIGHLIGHT else 9, alpha=0.85,
                    mec="white", mew=0.6)
            if m in HIGHLIGHT:
                ax.annotate(HIGHLIGHT[m], (v, GROUPS.index(g)), xytext=(0, 7), textcoords="offset points", fontsize=7,
                            ha="center", color="#2d2c28")
        ax.set_title(_short(n), fontsize=8)
        ax.set_xlabel("Mean cost (bps)")
    axes[0].set_yticks(range(len(GROUPS)))
    axes[0].set_yticklabels(GROUPS, fontsize=7.5)
    axes[0].set_ylim(len(GROUPS) - 0.5, -0.7)
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    B._save(fig, fname)
    plt.close(fig)


def fig_cost_tail_all():
    plt = B._plt()
    df = B.sets_df(B.SETS_PRIMARY["test"])
    if not len(df):
        return
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for m in sorted(df.method.unique()):
        g = grp(m)
        x, c = B.seed_vals(df, m, "mean").mean(), B.seed_vals(df, m, "cvar").mean()
        ax.plot(x, c, GMARK[g], color=GCOL[g], ms=6 if m not in HIGHLIGHT else 10, mec="white", mew=0.8, alpha=0.9)
        if m in HIGHLIGHT:
            ax.annotate(HIGHLIGHT[m], (x, c), xytext=(6, 4), textcoords="offset points", fontsize=8, color="#2d2c28")
    hs = [plt.Line2D([], [], ls="", marker=GMARK[g], color=GCOL[g], ms=6, label=g) for g in GROUPS]
    ax.legend(handles=hs, fontsize=7)
    ax.set_xlabel("Mean cost (hs), test")
    ax.set_ylabel("CVaR95 (hs), test")
    B._save(fig, "FX5_cost_vs_tail_all_methods")
    plt.close(fig)


# ------------------------------------------------------------------ report
def report(cfg=None):
    """Writes the extension tables and figures; returns the markdown lines for RESULTS.md."""
    cfg = cfg or load_config()
    md = ["# Extension: every method on standard benchmarks (amendments A6-A8, descriptive)", "",
          "Every method of the codebase with its earlier-study settings (no new tuning); benchmark grid of Nevmyvaka, "
          "Feng and Kearns (ICML 2006) and the LOBSTER 2012 sample day. Not part of the registered hypotheses.", ""]
    sc = scores()
    mt = B.save_table(methods_table(sc), "TX0_methods", "Every method in the extension with its group and the number of "
                      "trained runs and benchmark sets with results.")
    md += ["## Methods", "", mt.to_markdown(index=False), ""]
    if not len(sc["mean"]):
        md += ["No extension results yet.", ""]
        return md
    ap = B.save_table(all_primary(sc), "TX1_all_methods_primary", "Every method on the primary sets: mean cost over "
                      "seeds [95% bootstrap interval], CVaR95 (hs) and rank by mean cost among the methods evaluated.")
    md += ["## All methods, primary sets", "", ap.to_markdown(index=False), ""]
    tn = grid_table(sc, [b[0] for b in NFK], "TX2_NFK2006_grid", "Benchmark grid of Nevmyvaka, Feng and Kearns (2006): "
                    "AMZN, NVDA, QCOM, 5,000 / 10,000 shares, 2 / 8 minutes, test-period simulators. Mean cost (bps), "
                    "CVaR95 (hs), rank by mean cost.")
    tl = grid_table(sc, [b[0] for b in LOB], "TX3_LOBSTER2012", "LOBSTER sample day (2012-06-21; AAPL, AMZN, GOOG, "
                    "INTC, MSFT), evaluation-only queue-reactive simulator: the study's task mix and the share / horizon "
                    "grid. Mean cost (bps), CVaR95 (hs), rank by mean cost.")
    md += ["## Nevmyvaka-Feng-Kearns grid", "", tn.to_markdown(index=False), "", "## LOBSTER 2012", "",
           tl.to_markdown(index=False), ""]
    rk, res = rank_summary(sc)
    rk = B.save_table(rk.drop(columns="method"), "TX5_rank_summary", "Average rank of every method over the 24 "
                      "benchmark sets (amendment A8; 1 = cheapest; ranks among the methods with results on all sets).")
    B.NUM.setdefault("extension", {})["ranks"] = res
    for meas, nm in (("mean", "mean cost"), ("cvar", "CVaR95")):
        r = res.get(meas, {})
        if "cd" in r:
            md += [f"Average rank by {nm}: {r['k']} methods with all {len(BENCH)} sets; Friedman chi2 = "
                   f"{r['friedman_chi2']:.1f}, p = {B.fmt_p(r['friedman_p'])}; Nemenyi critical difference "
                   f"{r['cd']:.2f} ranks (descriptive: sets share policies and simulators).", ""]
        else:
            md += [f"Average rank by {nm}: fewer than 3 methods have all {len(BENCH)} sets so far ({r.get('n_sets', 0)} "
                   f"sets with results); partial ranks in the table.", ""]
    md += ["## Rank summary", "", rk.to_markdown(index=False), ""]
    bp = B.save_table(brace_position(sc), "TX6_BRACE_position", "Position of BRACE (constrained adversary, 5 seeds) on "
                      "every benchmark set: ranks by mean cost and CVaR95, cheapest method, and differences to "
                      "Almgren-Chriss and PPO with 95% seed-bootstrap intervals.")
    md += ["## Position of BRACE", "", bp.to_markdown(index=False), ""]
    losses = calib_losses()
    if losses:
        ct = calib_table(losses)
        md += ["## Simulator calibration quality (A7)", "", ct.to_markdown(index=False), ""]
        fm = flagged_markets(losses, cfg)
        if len(fm):
            md += ["## Markets with and without flagged assets (A7)", "", fm.to_markdown(index=False), ""]
    pe = other_sets(["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"],
                    ["baseline", "observation noise", "latency", "missing levels", "activity x0.8", "activity x1.2"],
                    "TX4_perturbations_all", "Every method under perturbations of the test simulator (mean cost, hs).")
    if len(pe):
        md += ["## Perturbations, every method", "", pe.to_markdown(index=False), ""]
    rb = risk_budget_all()
    if len(rb):
        md += ["## Risk-budget control, every method", "", rb.to_markdown(index=False), ""]
    fig_rank_heatmap(sc, res)
    fig_ranks(sc, res)
    fig_strips(sc, [b[0] for b in NFK], "FX3_NFK2006_grid", "Nevmyvaka-Feng-Kearns grid: every method (dots), by group")
    fig_strips(sc, [b[0] for b in LOB], "FX4_LOBSTER2012", "LOBSTER 2012 sample day: every method (dots), by group")
    fig_cost_tail_all()
    return md


if __name__ == "__main__":
    B.OUT.mkdir(parents=True, exist_ok=True)
    lines = report()
    (B.OUT / "EXTENSION.md").write_text("\n".join(lines) + "\n")
    json.dump(B.NUM, open(B.OUT / "numbers_extension.json", "w"), indent=1,
              default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print("V2_EXTENSION_REPORT_DONE")
