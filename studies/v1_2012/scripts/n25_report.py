"""Nasdaq 2025 study: report (tables, figures, results summary) from results/n25/summary.json.

  python scripts/n25_report.py [study root]     -> <root>/report/{RESULTS.md, tables/*.csv, figures/*.{pdf,png}}
Every number printed comes from summary.json (written by brace.exp.n25_analysis, checked by scripts/n25_verify.py).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "research_paper" / "src"))
import style as S  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/wd/users/s24124/BRACE_N25")
# part 2 may come from another copy of the study (it was evaluated on the DGX: /wd/users/s24124/BRACE_N25_P2)
P2 = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
OUT = ROOT / "report"
NAME = {"hybrid": "Hybrid (PPO, then evolution)", "ppo": "PPO", "es": "Evolution strategies", "ppo_matched": "PPO, matched compute",
        "ppo_qrr": "PPO, residual simulator", "brace": "Adversarial BRACE", "ensemble": "Cross-simulator ensemble",
        "lnac": "Logistic-normal actor-critic", "twap": "TWAP", "twap_l1": "TWAP with limit orders", "vwap": "VWAP",
        "ac_cal": "Almgren-Chriss", "best_expert": "Best single expert"}
ORDER = list(NAME)
SETTING = {"test_day": "Test day (12 Dec 2025)", "out_of_time": "Later months (May-June 2026)", "held_out_stocks": "Held-out stocks (MSFT, AMZN)",
           "fresh_stocks": "Fresh stocks (NVDA, TSLA, AMD, AVGO, NFLX; 12 Dec 2025)"}
SETNAME = {"e5_knn": "KNN resampling", "e5_abm": "agent-based", "e5_gen": "generative", "e9_hivol": "high volatility",
           "e9_horizon": "longer horizon", "e9_size": "larger order", "e13_base": "baseline", "e13_noise0.2": "observation noise",
           "e13_lat50": "latency", "e13_missing": "missing book levels", "e13_scale0.8": "activity x 0.8", "e13_scale1.2": "activity x 1.2"}


def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}".replace("-", "−")


def ci(m, lo, hi):
    return f2(m) if (lo is None or np.isnan(lo)) else f"{f2(m)} [{f2(lo)}, {f2(hi)}]"


def pv(p):
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join(out)


def verdict(r):
    if r["better"]:
        return "Better"
    if r["worse"]:
        return "Worse"
    return "No clear difference" if r["not_worse"] else "Inconclusive"


def comp_table(S_, label, ref):
    rows = []
    for r in S_[label]["rows"]:
        rows.append({"Setting": SETTING[r["setting"]], "Measure": r["measure"], NAME[ref] + " (hs)": f2(r["ref_mean"]),
                     NAME[r["other"]] + " (hs)": f2(r["other_mean"]), "Difference [95% CI]": ci(r["diff"], r["ci_lo"], r["ci_hi"]),
                     "p (Holm)": pv(r["p_holm"]), "Outcome": verdict(r)})
    return pd.DataFrame(rows)


def fig_cost_risk(G):
    """Test day: average cost against tail risk, one point per method with 95 % intervals."""
    g = G[G.setting == "test_day"].set_index("group")
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL * 0.62, 3.0))
    col = {"hybrid": S.BLUE, "ppo": S.ORANGE, "es": S.AQUA}
    mk = {"hybrid": "o", "ppo": "s", "es": "^"}
    for k in ORDER:
        if k not in g.index:
            continue
        r = g.loc[k]
        c, m = col.get(k, S.MUTED), mk.get(k, "D" if k in ("ppo_matched", "ppo_qrr", "brace", "ensemble", "lnac") else "x")
        if not np.isnan(r.mean_lo):
            ax.plot([r.mean_lo, r.mean_hi], [r.cvar_hs, r.cvar_hs], color=c, lw=0.9, zorder=2)
            ax.plot([r.mean_hs, r.mean_hs], [r.cvar_lo, r.cvar_hi], color=c, lw=0.9, zorder=2)
        ax.plot(r.mean_hs, r.cvar_hs, m, color=c, ms=5.5 if k in col else 4, mec="white", mew=0.6, zorder=3)
        ax.annotate(NAME[k], (r.mean_hs, r.cvar_hs), xytext=(4, 3), textcoords="offset points", fontsize=6,
                    color=S.INK if k in col else S.INK2)
    ax.set_xlabel("Average cost on the test day (hs, lower is better)")
    ax.set_ylabel("Tail risk: mean of the worst 5% (hs)")
    S.save(fig, OUT / "figures", "fig1_cost_vs_tail_risk")


def fig_risk_budget(curve):
    C = pd.DataFrame(curve)
    if not len(C):
        return
    fig, ax = plt.subplots(figsize=(S.SINGLE_COL, 2.5))
    for k, c, m in (("hybrid", S.BLUE, "o"), ("ppo", S.ORANGE, "s"), ("es", S.AQUA, "^"), ("ppo_matched", S.YELLOW, "D")):
        x = C[C.group == k].sort_values("kappa")
        if len(x):
            ax.plot(x.kappa, x.cvar_hs, marker=m, color=c, ms=3.5, label=NAME[k])
    lo, hi = C.kappa.min(), C.kappa.max()
    ax.plot([lo, hi], [lo, hi], color=S.INK2, lw=0.7, ls=(0, (3, 2)))
    ax.annotate("budget", (hi, hi), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=6, color=S.INK2)
    ax.set_xlabel("Risk budget (hs)")
    ax.set_ylabel("Realised tail risk (hs)")
    ax.legend(loc="upper left")
    S.save(fig, OUT / "figures", "fig2_risk_budget")


APPROACH_STYLE = {"deep RL": (S.ORANGE, "s"), "evolution": (S.AQUA, "^"), "combination": (S.BLUE, "o"),
                  "schedule": (S.GRAY if hasattr(S, "GRAY") else "0.4", "D"),
                  "schedule + evolution": (getattr(S, "PURPLE", "#7b3294"), "P"),
                  "adaptive schedule": (getattr(S, "PURPLE", "#7b3294"), "X"), "seed ensemble": (S.BLUE, "*")}


def fig_search(sel):
    """Validation-day score of every candidate (lower is better), grouped by approach."""
    D = pd.DataFrame(sel).sort_values("score", ascending=False)
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL * 0.62, 0.22 * len(D) + 0.8))
    for i, r in enumerate(D.itertuples()):
        c, m = APPROACH_STYLE[r.approach]
        if r.score_lo == r.score_lo:
            ax.plot([r.score_lo, r.score_hi], [i, i], color=c, lw=1.0)
        ax.plot(r.score, i, m, color=c, ms=5, mec="white", mew=0.6)
    ax.set_yticks(range(len(D)))
    ax.set_yticklabels(D.method)
    ax.set_xlabel("Validation-day score: mean cost + 10 × budget overshoot (hs, lower is better)")
    ax.grid(axis="y", visible=False)
    for k, (c, m) in APPROACH_STYLE.items():
        ax.plot([], [], m, color=c, label=k)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))     # outside the data area
    S.save(fig, OUT / "figures", "fig3_method_search")


def search_section(R):
    """Markdown lines for part 2 (method search), from results/n25_search/summary.json."""
    if not R.get("selection"):
        return []
    sel = pd.DataFrame(R["selection"])
    T = pd.DataFrame([{"Rank": int(r["rank"]), "Method": r["method"], "Approach": r["approach"],
                       "Stage": r.get("stage", "A"), "Seeds": int(r["n_seeds"]),
                       "Validation cost (hs)": f2(r["val_mean_hs"]), "Validation tail risk (hs)": f2(r["val_cvar_hs"]),
                       "Score [95% CI]": ci(r["score"], r["score_lo"], r["score_hi"])} for r in R["selection"]])
    T.to_csv(OUT / "tables" / "tab8_method_search_selection.csv", index=False)
    fig_search(R["selection"])
    lines = ["## Part 2: method search", "",
             "Candidates: four deep reinforcement-learning methods, four evolution methods and five combinations "
             "(deep RL first, then an evolution-searched correction) in stage A; stage B (fixed at 19:55, before any part-2 "
             "result) adds the rest of the deep-RL x evolution grid and two further evolution methods (ARS, SNES); "
             "stage C (fixed at 21:10) adds every part-1 method and fixed schedule as a candidate and OpenAI-ES on the "
             "robust part-1 policies. "
             "Rules fixed before training (configs/n25_search.yaml): "
             "the method with the best validation-day score is selected; only then is it compared with PPO on the test day, "
             "the later months and the held-out stocks.", "",
             "**Table 8. Ranking on the validation day (11 Dec 2025).**", "", md_table(T), "",
             "![Validation-day score of every candidate](figures/fig3_method_search.png)", ""]
    for sfx, key, label, tab in (("", "selected", "Stage A (the 13 candidates registered at 13:00)", "9"),
                                 ("_b", "selected_b", "Stage B (28 candidates, fixed at 19:55)", "9b"),
                                 ("_c", "selected_c", "Stage C (42 candidates, fixed at 21:10; the final answer of stages A-C)", "9c")):
        if "confirmation" + sfx not in R:
            continue
        c = R["confirmation" + sfx]
        rows = [{"Setting": SETTING[r["setting"]], "Measure": r["measure"], R[key] + " (hs)": f2(r["ref_mean"]),
                 "PPO (hs)": f2(r["other_mean"]), "Difference [95% CI]": ci(r["diff"], r["ci_lo"], r["ci_hi"]),
                 "p (Holm)": pv(r["p_holm"]), "Outcome": verdict(r)} for r in c["rows"]]
        T9 = pd.DataFrame(rows)
        T9.to_csv(OUT / "tables" / f"tab{tab}_selected_vs_ppo.csv", index=False)
        claim = ("supported" if R.get("claim_supported" + sfx) else "not supported as stated")
        lines += [f"**{label}: selected method {R[key]}.** Against PPO it is clearly better on {c['n_better']} of {c['n']} "
                  f"comparisons, not worse on {c['n_not_worse']}, worse on {c['n_worse']}; the registered claim is {claim}.", "",
                  f"**Table {tab}. {R[key]} against PPO.**", "", md_table(T9), ""]
    D = pd.DataFrame(R.get("all_candidates", []))
    if len(D):
        rows = []
        for m in sel.method:
            x = D[D.method == m].set_index("setting")
            r = {"Method": m}
            for st in ("test_day", "out_of_time", "held_out_stocks"):
                if st in x.index:
                    r[SETTING[st] + ": cost"] = f2(x.loc[st].mean_hs)
                    r[SETTING[st] + ": tail risk"] = f2(x.loc[st].cvar_hs)
            for st in ("e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size"):
                if st in x.index:
                    r[SETNAME[st]] = f2(x.loc[st].mean_hs)
            rows.append(r)
        T10 = pd.DataFrame(rows).fillna("n/a")
        T10.to_csv(OUT / "tables" / "tab10_all_candidates.csv", index=False)
        lines += ["**Table 10. Every candidate everywhere** (average cost and tail risk in hs, mean over seeds; "
                  "descriptive, no test).", "", md_table(T10), ""]
    if R.get("risk_budget"):
        T11 = pd.DataFrame([{"Method": r["method"], "Seeds": r["n_seeds"], "Budget levels met (%)": f"{100 * r['fraction_mean']:.0f}"}
                            for r in R["risk_budget"]])
        T11.to_csv(OUT / "tables" / "tab11_search_risk_budget.csv", index=False)
        lines += ["**Table 11. Risk-budget control of the candidates** (share of 10 budget levels met; criterion 90%).", "", md_table(T11), ""]
    return lines


def stage_d_section(R):
    """Stage D (configs/n25_search.yaml, stage_d): fixed after stages A-C were known; decisive check on fresh stocks."""
    if "selected_d" not in R:
        return []
    def ctab(sfx, ref):
        c = R["confirmation" + sfx]
        return c, pd.DataFrame([{"Setting": SETTING[r["setting"]], "Measure": r["measure"], ref + " (hs)": f2(r["ref_mean"]),
                                 r["other"] + " (hs)": f2(r["other_mean"]), "Difference [95% CI]": ci(r["diff"], r["ci_lo"], r["ci_hi"]),
                                 "p (Holm)": pv(r["p_holm"]), "Outcome": verdict(r)} for r in c["rows"]])
    sel = pd.DataFrame(R["selection"])
    nd = int((sel.stage == "D").sum())
    lines = ["## Part 2, stage D: corrections on Almgren-Chriss, adaptive schedule, seed ensembles, fresh stocks", "",
             "Stage D was fixed on 13 Nov 2026 at 06:10 (configs/n25_search.yaml, stage_d), after every stage A-C result was "
             "known, so it is reported separately and the stage-C answer above is unchanged. It adds " + str(nd) + " candidates "
             "(the same evolution-searched correction on top of the calibrated Almgren-Chriss schedule with four search methods, "
             "the adaptive Almgren-Chriss schedule A11, seed ensembles of the three best learned stage-C candidates, and a "
             "budget-aware Almgren-Chriss) and a confirmation set that no policy had been evaluated on before: five stocks "
             "never used in the study (NVDA, TSLA, AMD, AVGO, NFLX, the five most active unused stocks on the test day), "
             "with a simulator built by the study's own procedure. Selection uses the same validation-day score over all "
             "candidates of stages A-D (Table 8, stage column). Only the fresh-stock comparisons are decisive.", ""]
    for sfx, ref, label, tab, decisive in (("_d", R["selected_d"], "seen sets (reported, not decisive)", "12", False),
                                           ("_d_fresh", R["selected_d"], "fresh stocks (decisive)", "13", True)):
        if "confirmation" + sfx not in R:
            continue
        c, T = ctab(sfx, ref)
        T.to_csv(OUT / "tables" / f"tab{tab}_stage_d_selected_vs_ppo.csv", index=False)
        claim = ("supported" if R.get("claim_supported" + sfx) else "not supported")
        lines += [f"**Stage D selected method: {ref}; against PPO on the {label}:** better on {c['n_better']} of {c['n']}, "
                  f"not worse on {c['n_not_worse']}, worse on {c['n_worse']}" + (f"; the stage-D claim is {claim}." if decisive else "."), "",
                  f"**Table {tab}. {ref} against PPO, {label}.**", "", md_table(T), ""]
    if "confirmation_d_vs_ac" in R:
        c, T = ctab("_d_vs_ac", R["best_learned_d"])
        T.to_csv(OUT / "tables" / "tab14_best_learned_vs_ac_fresh.csv", index=False)
        lines += [f"**Best learned candidate ({R['best_learned_d']}, lowest validation score among non-schedule candidates) "
                  f"against Almgren-Chriss on the fresh stocks:** better on {c['n_better']} of {c['n']}, worse on {c['n_worse']}.", "",
                  "**Table 14. Best learned candidate against Almgren-Chriss, fresh stocks.**", "", md_table(T), ""]
    D = pd.DataFrame(R.get("all_candidates", []))
    if len(D):
        rows = []
        for m in sel.method:
            x = D[(D.method == m) & (D.setting == "fresh_stocks")]
            if len(x):
                x = x.iloc[0]
                rows.append({"Method": m, "Stage": sel[sel.method == m].stage.iloc[0], "Seeds": int(x.n_seeds),
                             "Fresh stocks: cost [95% CI]": ci(x.mean_hs, x.mean_lo, x.mean_hi),
                             "Fresh stocks: tail risk [95% CI]": ci(x.cvar_hs, x.cvar_lo, x.cvar_hi)})
        if rows:
            T15 = pd.DataFrame(rows)
            T15.to_csv(OUT / "tables" / "tab15_fresh_stocks_all.csv", index=False)
            lines += ["**Table 15. Every candidate on the fresh stocks** (in validation-rank order; descriptive).", "", md_table(T15), ""]
            lines += fresh_per_stock()
        dsets = [f"d_{k}" for k in ("e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size", "e13_base", "e13_noise0.2",
                                    "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2")]
        rows = []
        for m in sel.method:
            x = D[(D.method == m) & D.setting.isin(dsets)].set_index("setting")
            if len(x):
                rows.append({"Method": m, **{SETNAME[k[2:]]: f2(x.loc[k].mean_hs) if k in x.index else "n/a" for k in dsets}})
        if rows:
            T16 = pd.DataFrame(rows)
            T16.to_csv(OUT / "tables" / "tab16_stage_d_stress.csv", index=False)
            lines += ["**Table 16. Unseen simulators, shifts and perturbations, all on the B200** (average cost, hs; the 10 best "
                      "stage-C candidates, every stage-D candidate and PPO; descriptive).", "", md_table(T16), ""]
    if R.get("risk_budget_d"):
        T17 = pd.DataFrame([{"Method": r["method"], "Seeds": r["n_seeds"], "Budget levels met (%)": f"{100 * r['fraction_mean']:.0f}",
                             "Per seed (%)": ", ".join(f"{100 * v:.0f}" for v in r["per_seed"])} for r in R["risk_budget_d"]])
        T17.to_csv(OUT / "tables" / "tab17_stage_d_risk_budget.csv", index=False)
        lines += ["**Table 17. Risk-budget control, all on the B200** (share of the 10 budget levels at which the 95% upper bound "
                  "of tail risk is within the budget; criterion 90%).", "", md_table(T17), ""]
        if R.get("risk_budget_curve_d"):
            fig_budget_d(pd.DataFrame(R["risk_budget_curve_d"]))
            lines += ["![Tail risk against the risk budget, stage D](figures/fig4_stage_d_risk_budget.png)", ""]
    return lines


FRESH_GROUPS = {"Almgren-Chriss": ("ac_cal@qrr_s",), "TWAP": ("twap@qrr_s",), "TWAP with limit orders": ("twap_l1@qrr_s",),
                "Double DQN (order placement)": ("ddqn_place@qr_s",), "PPO": ("stack@qr_s",)}   # PPO runs are stack@qr


def fresh_per_stock():
    """Unregistered, descriptive (added 14 Nov 2026 after the stage-D results): per-stock costs on the fresh stocks and on
    the original test day for the market-order schedules and the two limit-order strategies, from the episode files."""
    ep = P2 / "results" / "episodes"
    if not (ep / "n25_fresh_test").exists() or not (ep / "e4").exists():
        return []
    rows = []
    for setname, label in (("n25_fresh_test", "fresh stocks"), ("e4", "original test day (training stocks)")):
        d = pd.read_parquet(ep / setname, columns=["run_id", "asset", "is_bps", "is_hs", "n_lim", "n_mo"])
        for g, pre in FRESH_GROUPS.items():
            x = d[d.run_id.str.startswith(pre)]
            if not len(x):
                continue
            per_seed = x.groupby(["run_id", "asset"]).is_bps.mean().groupby("asset").mean()   # each seed weighs the same
            r = {"Method": g, "Set": label, "Seeds": x.run_id.nunique()}
            r.update({a: f2(float(v)) for a, v in per_seed.items()})
            r["Average of stocks (bps)"] = f2(float(per_seed.mean()))
            r["Limit orders per order"] = f2(float(x.n_lim.mean()))
            rows.append(r)
    if not rows:
        return []
    T = pd.DataFrame(rows).fillna("")
    stocks = [a for a in ("NVDA", "TSLA", "AMD", "AVGO", "NFLX", "INTC", "AAPL", "GOOG") if a in T.columns]
    T = T[["Method", "Set", "Seeds"] + stocks + ["Average of stocks (bps)", "Limit orders per order"]]
    T.to_csv(OUT / "tables" / "tab15b_fresh_per_stock_bps.csv", index=False)
    vol = []
    for nm, p in (("fresh", Path("/wd/users/s24124/BRACE_N25F/results/calibration/calibration_report.json")),
                  ("original", ROOT / "results" / "calibration" / "calibration_report.json")):
        if p.exists():
            th = json.load(open(p)).get("theta_fit_test") or {}
            vol += [f"{a} {float(v['target_rv_w2']):.2f}" for a, v in th.items() if isinstance(v, dict) and "target_rv_w2" in v]
    return ["**Unregistered observation (added 14 Nov 2026, after the stage-D results were known; descriptive only).** "
            "On the fresh stocks the strategies that work with limit orders (TWAP with limit orders, the Double DQN "
            "order-placement policy) cost much less than every market-order schedule, including Almgren-Chriss, although they "
            "are among the worst on the validation day, test day and later months of the original stocks (Tables 8 and 15). "
            "Table 15b shows that the gap comes mainly from NVDA and TSLA (and AVGO, NFLX), not from AMD. These are the stocks "
            "whose price moves fastest relative to the price grid (real price variance per second in squared grid units, the "
            "simulator's calibration target: " + ", ".join(vol) + "; the first five are the fresh stocks); no original stock is "
            "in that range, so the study's selection day could not show this. The simulator's queues are thinner than the real "
            "ones on both stock sets (calibration report), so that alone does not explain the difference. This was not a "
            "registered comparison and is not a claim that these strategies are better; it says that the ranking of "
            "strategies may not carry over to very active, fast-moving stocks, which a registered test would have to check.", "",
            "**Table 15b. Cost per stock in basis points of the arrival price** (lower is better; mean over seeds; "
            "descriptive).", "", md_table(T), ""]


def fig_budget_d(C):
    """Stage-D risk-budget grid: 95% upper bound of tail risk against the requested budget (mean over seeds)."""
    keep = [m for m in ("PPO", "Almgren-Chriss", "Budget-aware Almgren-Chriss", "A2C + genetic algorithm", "PPO + separable CMA-ES",
                        "Almgren-Chriss + separable CMA-ES", "Almgren-Chriss + genetic algorithm", "Adaptive Almgren-Chriss (A11)")
            if m in set(C.method)]
    if not keep:
        return
    fig, ax = plt.subplots(figsize=(S.DOUBLE_COL * 0.62, 3.0))
    pal = [S.ORANGE, "0.35", "0.6", S.BLUE, S.AQUA, getattr(S, "PURPLE", "#7b3294"), "#c2a5cf", "#1b7837"]
    for m, c in zip(keep, pal):
        x = C[C.method == m].sort_values("kappa")
        ax.plot(x.kappa, x.cvar_ub, "-o", color=c, ms=3, lw=1.2, label=m)
    k = np.sort(C.kappa.unique())
    ax.plot(k, k, "--", color="0.2", lw=0.8, label="budget")
    ax.set_xlabel("Requested risk budget (hs)")
    ax.set_ylabel("95% upper bound of tail risk (hs)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    S.save(fig, OUT / "figures", "fig4_stage_d_risk_budget")


def stage_d_provenance():
    """Stage D: the registered text, the fresh simulator's calibration, hardware and checks."""
    lines = []
    cfg = ROOT / "configs" / "n25_search.yaml"
    if cfg.exists():
        d = (yaml.safe_load(open(cfg)) or {}).get("stage_d")
        if d:
            lines += ["**Stage D: provenance.**", "",
                      f"- Registered {' '.join(str(d.get('date', '')).split())} ({' '.join(str(d.get('integrity', '')).split())})",
                      f"- Clarification {' '.join(str(d.get('clarification', '')).split())}"]
    fz = Path("/wd/users/s24124/BRACE_N25F/results/calibration/calibration_report.json")
    if fz.exists():
        c = json.load(open(fz))
        vll = c.get("test_residual_val_ll")
        th = c.get("theta_fit_test") or {}
        loss = {k: round(float(v.get("loss", np.nan)), 2) for k, v in th.items() if isinstance(v, dict) and "loss" in v}
        o = ROOT / "results" / "calibration" / "calibration_report.json"
        oc = json.load(open(o)) if o.exists() else {}
        ol = [float(v["loss"]) for v in (oc.get("theta_fit_test") or {}).values() if isinstance(v, dict) and "loss" in v]
        ref = (f" (original five stocks, same day: {float(oc['test_residual_val_ll']):.3f}; fit loss {min(ol):.2f}-{max(ol):.2f})"
               if oc.get("test_residual_val_ll") is not None and ol else "")
        vs = f"{float(vll):.3f}" if vll is not None else "n/a"
        lines += [f"- Fresh-stock simulator (BRACE_N25F, built from the fresh stocks' own test-day data): residual model "
                  f"validation log-likelihood per event {vs}; price-move fit loss per stock "
                  f"{', '.join(f'{k} {v:.2f}' for k, v in loss.items()) if loss else 'n/a'}{ref}."]
    hw = P2 / "logs" / "dgx_hardware_d.txt"
    if hw.exists():
        lines += [f"- Stage-D evaluation hardware: {'; '.join(l.strip() for l in hw.read_text().splitlines() if l.strip())}."]
    lines += ["- Training of the stage-D runs: cluster Quadro GP100 and GTX 1080 Ti nodes (the DGX node was reserved for "
              "another partition's job); every stage-D evaluation on the B200."]
    return lines + [""] if lines else []


def part2_provenance():
    """Where part 2 was evaluated, its dated amendments, the hardware comparison and both independent checks."""
    lines = ["**Part 2: provenance and checks.**", ""]
    cfg = ROOT / "configs" / "n25_search.yaml"
    if cfg.exists():
        for a in (yaml.safe_load(open(cfg)) or {}).get("amendments", []):
            lines += [f"- Amendment ({' '.join(str(a.get('date', '')).split())}): {' '.join(str(a.get('what', '')).split())}"]
    hw = P2 / "logs" / "dgx_hardware.txt"
    if hw.exists():
        lines += [f"- Part-2 evaluation hardware: {'; '.join(l.strip() for l in hw.read_text().splitlines()[1:] if l.strip())}."]
    rp = P2 / "report" / "dgx_repro.md"
    if rp.exists():
        s = [l for l in rp.read_text().splitlines()[1:] if l.strip() and not l.startswith("```")][:2]
        lines += [f"- Same policies on both GPU types (part-1 GTX 1080 Ti against part-2 hardware): {' '.join(s)}"]
    for name, root in (("part 1", ROOT), ("part 2", P2)):
        vr = root / "report" / "verification_report.md"
        if vr.exists():
            s = [l for l in vr.read_text().splitlines() if l.startswith("Numbers recomputed")]
            if s:
                lines += [f"- Independent check, {name}: {s[0]}"]
    return lines + [""]


def main():
    S_ = json.load(open(ROOT / "results" / "n25" / "summary.json"))
    pre = yaml.safe_load(open(ROOT / "configs" / "n25_prereg.yaml"))
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    S.setup()
    G = pd.DataFrame(S_["groups"])
    # ---- Table 1: registered comparisons
    T1 = comp_table(S_, "primary", "hybrid")
    T1.to_csv(OUT / "tables" / "tab1_hybrid_vs_ppo.csv", index=False)
    # ---- Table 2: every method on the three settings
    rows = []
    for k in ORDER:
        r = {"Method": NAME[k]}
        for st in SETTING:
            x = G[(G.setting == st) & (G.group == k)]
            if len(x):
                x = x.iloc[0]
                r["Seeds"] = int(x.n_seeds)
                r[SETTING[st] + ": cost"] = ci(x.mean_hs, x.mean_lo, x.mean_hi)
                r[SETTING[st] + ": tail risk"] = ci(x.cvar_hs, x.cvar_lo, x.cvar_hi)
        if len(r) > 1:
            rows.append(r)
    T2 = pd.DataFrame(rows).fillna("n/a")
    T2.to_csv(OUT / "tables" / "tab2_all_methods.csv", index=False)
    # ---- Table 3: components and compute control
    T3 = pd.concat([comp_table(S_, lab, "hybrid").rename(columns=lambda c: c) for lab in ("vs_es", "vs_ppo_matched") if lab in S_], keys=None)
    T3s = {lab: comp_table(S_, lab, a) for lab, a in (("vs_es", "hybrid"), ("vs_ppo_matched", "hybrid"), ("es_vs_ppo", "es")) if lab in S_}
    for lab, t in T3s.items():
        t.to_csv(OUT / "tables" / f"tab3_{lab}.csv", index=False)
    # ---- Table 4: risk budget
    rb = S_.get("risk_budget", {})
    T4 = pd.DataFrame([{"Method": NAME[g], "Seeds": v["n_seeds"], "Budget levels met (%)": f"{100 * v['fraction_mean']:.0f}",
                        "Per seed (%)": ", ".join(f"{100 * x:.0f}" for x in v["per_seed"])} for g, v in rb.items()])
    T4.to_csv(OUT / "tables" / "tab4_risk_budget.csv", index=False)
    # ---- Table 5: unseen simulators, shifts, perturbations
    rows = []
    for st, nm in SETNAME.items():
        x = G[G.setting == st].set_index("group")
        if not len(x):
            continue
        r = {"Condition": nm}
        for k in ("hybrid", "ppo", "es", "ppo_matched", "ac_cal", "twap"):
            r[NAME[k]] = f2(x.loc[k].mean_hs) if k in x.index else "n/a"
        rows.append(r)
    T5 = pd.DataFrame(rows)
    T5.to_csv(OUT / "tables" / "tab5_other_conditions.csv", index=False)
    # ---- Table 6: compute; per stock
    T6 = pd.DataFrame([{"Method": NAME[r["group"]], "Runs": r["n"], "Simulated orders per run": f"{r['episodes_mean']:,.0f}" if r["episodes_mean"] == r["episodes_mean"] else "n/a",
                        "Training time per run (min)": f"{r['train_sec_mean'] / 60:.0f}"} for r in S_.get("compute", []) if r["group"] in NAME])
    T6.to_csv(OUT / "tables" / "tab6_compute.csv", index=False)
    PS = pd.DataFrame(S_.get("per_stock", []))
    rows = []
    if len(PS):
        for (st, a), x in PS.groupby(["set", "asset"]):
            x = x.set_index("group")
            rows.append({"Day": "Test day" if st == "e4" else "Later months", "Stock": a,
                         **{NAME[k]: f2(x.loc[k].mean_hs) if k in x.index else "n/a" for k in ("hybrid", "ppo", "es", "ac_cal", "twap")}})
    T7 = pd.DataFrame(rows)
    T7.to_csv(OUT / "tables" / "tab7_per_stock.csv", index=False)
    fig_cost_risk(G)
    fig_risk_budget(S_.get("risk_budget_curve", []))
    # ---- text
    p = S_["primary"]
    head = ("**The registered headline claim is supported.**" if S_.get("headline_supported") else
            "**The registered headline claim is not supported as stated.**")
    best = G[G.setting == "test_day"].sort_values("mean_hs")
    lines = [
        "# Nasdaq 2025 study: results", "",
        f"Scope: Nasdaq order-by-order data rebuilt from the exchange's public sample days. Training on 8-10 December 2025, "
        f"validation on 11 December, test on 12 December; later-months test on 15 and 18 May and 12 June 2026. Training stocks "
        f"INTC, AAPL, GOOG; held-out stocks MSFT, AMZN. Costs are implementation shortfall in half-spreads (hs, lower is better); "
        f"tail risk is the mean of the worst 5% of orders. The unit of inference is the training seed. Test rules were fixed "
        f"before training ({ROOT.name}/configs/n25_prereg.yaml, {S_.get('prereg_amendments', 0)} dated amendments, all before evaluation).", "",
        "## Headline", "",
        f"{head} The hybrid is clearly better than PPO on {p['n_better']} of {p['n']} registered comparisons, not worse on "
        f"{p['n_not_worse']}, and clearly worse on {p['n_worse']} (rule: better on at least 3 and not worse on the rest).", "",
        "**Table 1. Hybrid against PPO (registered comparisons).**", "", md_table(T1), "",
        "## All methods", "",
        f"Lowest average cost on the test day: {NAME[best.iloc[0].group]} ({f2(best.iloc[0].mean_hs)} hs); TWAP: "
        f"{f2(float(best[best.group == 'twap'].mean_hs.iloc[0])) if (best.group == 'twap').any() else 'n/a'} hs.", "",
        "**Table 2. Average cost and tail risk (hs), mean over seeds [95% bootstrap interval].**", "", md_table(T2), "",
        "![Average cost against tail risk on the test day](figures/fig1_cost_vs_tail_risk.png)", "",
        "## Is the combination better than its parts, and is it more than extra compute?", ""]
    for lab, title in (("vs_es", "Hybrid against evolution strategies alone"), ("vs_ppo_matched", "Hybrid against PPO given the same number of simulated orders"),
                       ("es_vs_ppo", "Evolution strategies alone against PPO")):
        if lab in T3s:
            s = S_[lab]
            lines += [f"**{title}:** better on {s['n_better']} of {s['n']}, not worse on {s['n_not_worse']}, worse on {s['n_worse']}.", "", md_table(T3s[lab]), ""]
    if len(T4):
        lines += ["## Risk-budget control", "", "Share of 10 budget levels at which the 95% upper bound of tail risk stays within the budget (criterion 90%).", "",
                  md_table(T4), "", "![Realised tail risk against the budget](figures/fig2_risk_budget.png)", ""]
    if len(T5):
        lines += ["## Unseen simulators, shifts and perturbations", "", "Average cost (hs).", "", md_table(T5), ""]
    if len(T7):
        lines += ["## Per stock", "", "Average cost (hs).", "", md_table(T7), ""]
    if len(T6):
        lines += ["## Compute", "", md_table(T6), ""]
    sp = P2 / "results" / "n25_search" / "summary.json"
    if sp.exists():
        Rs = json.load(open(sp))
        lines += search_section(Rs)
        lines += part2_provenance()
        lines += stage_d_section(Rs)
        lines += stage_d_provenance()
    lines += ["## Notes recorded before evaluation", ""]
    lines += [f"- {a['date']}: {' '.join(a['text'].split())}" for a in pre.get("amendments", [])]
    lines += ["", "## Limitations", "",
              "- Five training days and five stocks; one test day. Intervals are bootstraps over 5-10 seeds.",
              "- All evaluations are in calibrated simulators, not in the live market.",
              "- The later-months simulators are poorly calibrated for four of the five stocks (see the notes above).",
              f"- Missing evaluation files: {len(S_.get('missing', []))}.",
              "- Common random numbers: within one evaluation process, the first policy evaluated on a newly built simulator "
              "draws different random numbers from the policies evaluated after it, which all share identical draws "
              "(checked 13 Nov 2026). The draws come from the same distribution, so nothing is biased, but pairing across policies holds "
              "only for the later policies; every registered test compares seeds (or a fixed value), not paired episodes, except "
              "the stage-D comparison of two single policies, whose paired bootstrap stays valid without pairing.",
              "- Stage D was designed after the stage A-C results were known; only its fresh-stock comparisons are free of that.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print(f"report written to {OUT}")


if __name__ == "__main__":
    main()
