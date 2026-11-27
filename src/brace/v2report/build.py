"""BRACE v2 report: every table, figure and number from the stored episodes (results/episodes), following
configs/v2_prereg.yaml. Works on partial results (missing pieces are reported as missing, never filled in).

  BRACE_ROOT=<full_implementation> python -m brace.v2report.build
Outputs: results/v2/tables/*.csv + *.tex, results/v2/figures/*.png + *.pdf, results/v2/RESULTS.md,
results/v2/numbers.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from brace.utils.common import DATA_PROC, RESULTS, load_config
from brace.v2report import stats as S

OUT = RESULTS / "v2"
TAB, FIG = OUT / "tables", OUT / "figures"
EP = RESULTS / "episodes"
# method -> (label, family colour slot, marker); schedules are one deterministic policy
METHODS = {
    "ac_cal": ("Almgren-Chriss (AC)", 0, "o"), "ac_lo": ("AC, passive child orders", 4, "s"),
    "ac_lo_imb": ("AC, passive + imbalance gate", 4, "D"), "ac_budget": ("Budget-aware AC", 0, "^"),
    "twap": ("TWAP", 5, "o"), "twap_l1": ("TWAP with limit orders", 5, "s"), "vwap": ("VWAP", 5, "^"),
    "best_expert": ("Best single expert", 5, "D"), "stack": ("PPO", 1, "o"), "stack_dr": ("PPO, day-randomised", 2, "o"),
    "es": ("Evolution strategies", 3, "o"), "ppo_es": ("PPO then ES (hybrid)", 3, "s"), "ac_cem": ("AC + CEM correction", 3, "D"),
    "ddqn_place": ("Double DQN (placement)", 7, "o"), "a4": ("Cross-simulator ensemble", 6, "o"),
    "brace": ("BRACE (constrained adversary)", 6, "s")}
SCHED = {"ac_cal", "ac_lo", "ac_lo_imb", "ac_budget", "twap", "twap_l1", "vwap", "best_expert"}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # dataviz reference
SETS_PRIMARY = {"test": ["v2_test"], "later_test": ["v2_oot"], "held_out": ["v2_heldout_test", "v2_heldout_oot"]}
SET_LABEL = {"test": "Test (8-12 Dec 2025)", "later_test": "Later test (May-Jun 2026)", "held_out": "Held-out stocks"}
NUM = {}
INCLUDE_A10 = False          # set True only by brace.v2report.a10 (see load)


# ------------------------------------------------------------------ loading
def load(set_name):
    d = EP / set_name
    if not d.exists():
        return pd.DataFrame()
    fs = sorted(d.glob("*.parquet"))
    # amendment A10: stack@qrr (PPO on BRACE's training simulator) would share the method name "stack" with PPO
    # (stack@qr); it is kept out of every published table and loaded, as method "stack_qrr", only by brace.v2report.a10
    if not INCLUDE_A10:
        fs = [f for f in fs if not f.name.startswith("stack@qrr_")]
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["method"] = df.run_id.str.split("@").str[0]
    df.loc[df.run_id.str.startswith("stack@qrr_"), "method"] = "stack_qrr"
    df["seed"] = df.run_id.str.rsplit("_s", n=1).str[1].astype(int)
    df["ep"] = df.groupby("run_id").cumcount()
    return df


_CACHE = {}


def sets_df(names):
    key = tuple(names)
    if key not in _CACHE:
        parts = []
        for n in names:
            x = load(n)
            if len(x):
                x = x.copy()
                x["ep"] = x["ep"] + 10 ** 6 * names.index(n)      # episode ids unique across pooled sets
                parts.append(x)
        _CACHE[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _CACHE[key]


def seed_vals(df, m, measure="mean", col="is_hs"):
    if not len(df):                                   # set not evaluated yet
        return np.array([])
    x = df[df.method == m]
    if not len(x):
        return np.array([])
    f = (lambda v: float(np.mean(v))) if measure == "mean" else S.cvar
    return np.array([f(g[col].values) for _, g in x.groupby("seed")])


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def save_table(df, name, caption):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = "l" * len(df.columns)
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
             f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(_tex(c) for c in df.columns) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_tex(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    return df


def _tex(v):
    s = str(v)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("<", "$<$"),
                 (">", "$>$"), ("−", "$-$")):
        s = s.replace(a, b)
    return s


# ------------------------------------------------------------------ registered comparisons
def seed_comparison(a, b, name):
    """a minus b over seeds (schedules = one value), mean cost and CVaR, on the three primary settings; Holm over 6."""
    rows = []
    for key, names in SETS_PRIMARY.items():
        df = sets_df(names)
        for meas in ("mean", "cvar"):
            xa, xb = seed_vals(df, a, meas), seed_vals(df, b, meas)
            if len(xa) == 0 or len(xb) == 0:
                rows.append({"setting": SET_LABEL[key], "measure": meas, "missing": True})
                continue
            d, lo, hi = S.boot_diff(xa, xb)
            rows.append({"setting": SET_LABEL[key], "measure": meas, "a": xa.mean(), "b": xb.mean(), "n_a": len(xa),
                         "n_b": len(xb), "diff": d, "lo": lo, "hi": hi, "p": S.welch_p(xa, xb)})
    return _finish(rows, a, b, name)


def paired_comparison(a, b, name):
    """Single fixed policies a and b: paired episode bootstrap on common random numbers."""
    rows = []
    for key, names in SETS_PRIMARY.items():
        df = sets_df(names)
        xa = df[df.method == a].sort_values("ep")
        xb = df[df.method == b].sort_values("ep")
        for meas in ("mean", "cvar"):
            if not len(xa) or not len(xb) or len(xa) != len(xb):
                rows.append({"setting": SET_LABEL[key], "measure": meas, "missing": True})
                continue
            d, lo, hi, p = S.paired_episode(xa.is_hs.values, xb.is_hs.values, measure=meas)
            fa = np.mean if meas == "mean" else S.cvar
            rows.append({"setting": SET_LABEL[key], "measure": meas, "a": float(fa(xa.is_hs.values)),
                         "b": float(fa(xb.is_hs.values)), "n_a": 1, "n_b": 1, "diff": d, "lo": lo, "hi": hi, "p": p})
    return _finish(rows, a, b, name)


def _finish(rows, a, b, name):
    ok = [r for r in rows if not r.get("missing")]
    ph = S.holm([r["p"] for r in ok]) if ok else []
    for r, p in zip(ok, ph):
        r["p_holm"] = float(p)
        r["outcome"] = S.outcome(r["diff"], r["lo"], r["hi"], p)
    nb = sum(r.get("outcome") == "Better" for r in ok)
    nw = sum(r.get("outcome") == "Worse" for r in ok)
    nnw = sum(r.get("outcome") in ("Better", "Not worse", "No clear difference") and r["hi"] < 0.10 for r in ok)
    supported = len(ok) == 6 and nb >= 3 and nnw == 6
    NUM[name] = {"a": a, "b": b, "better": nb, "worse": nw, "not_worse": nnw, "n": len(ok), "supported": bool(supported),
                 "rows": rows}
    la, lb = METHODS[a][0], METHODS[b][0]
    tab = pd.DataFrame([{"Setting": r["setting"], "Measure": "mean cost" if r["measure"] == "mean" else "CVaR95",
                         f"{la} (hs)": fmt(r.get("a")), f"{lb} (hs)": fmt(r.get("b")),
                         "Difference [95% CI]": "missing" if r.get("missing") else f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]",
                         "p (Holm)": fmt_p(r.get("p_holm")), "Outcome": r.get("outcome", "missing")} for r in rows])
    return tab, supported, nb, nw, len(ok)


# ------------------------------------------------------------------ descriptive tables
def all_methods_table():
    rows = []
    for m, (lab, _, _) in METHODS.items():
        r = {"Method": lab, "Seeds": ""}
        for key, names in SETS_PRIMARY.items():
            df = sets_df(names)
            xm, xc = seed_vals(df, m, "mean"), seed_vals(df, m, "cvar")
            if len(xm):
                r["Seeds"] = str(len(xm))
                if len(xm) > 1:
                    _, lo, hi = S.boot_diff(xm, [0.0])
                    r[f"{SET_LABEL[key]}: cost"] = f"{xm.mean():.2f} [{lo:.2f}, {hi:.2f}]"
                else:
                    r[f"{SET_LABEL[key]}: cost"] = f"{xm.mean():.2f}"
                r[f"{SET_LABEL[key]}: CVaR95"] = f"{xc.mean():.2f}"
                bps = seed_vals(df, m, "mean", "is_bps")
                r[f"{SET_LABEL[key]}: bps"] = f"{bps.mean():.2f}"
                NUM.setdefault("all_methods", {}).setdefault(m, {})[key] = {"mean_hs": float(xm.mean()), "cvar_hs": float(xc.mean()),
                                                                           "mean_bps": float(bps.mean()), "seeds": int(len(xm))}
        rows.append(r)
    return pd.DataFrame(rows).fillna("")


def sets_table(names, labels, fname, caption):
    rows = []
    for m, (lab, _, _) in METHODS.items():
        r = {"Method": lab}
        for n, l in zip(names, labels):
            df = sets_df([n])
            x = seed_vals(df, m, "mean")
            r[l] = fmt(x.mean()) if len(x) else ""
            if len(x):
                NUM.setdefault(fname, {}).setdefault(m, {})[n] = float(x.mean())
        rows.append(r)
    return save_table(pd.DataFrame(rows), fname, caption)


# ------------------------------------------------------------------ day-level analysis
def day_tasks(cfg):
    days = [d["date"] for d in cfg["data"]["days"] if d["split"] in ("test", "oot")]
    return [f"v2_dayT_{d}" for d in days] + [f"v2_dayH_{d}" for d in days]


def task_matrix(cfg, m, norm=True):
    """[tasks, seeds] per-seed mean cost on every per-day set; normalised (cost - AC) / TWAP if norm."""
    mats = []
    for t in day_tasks(cfg):
        df = load(t)
        if not len(df):
            return None
        x = seed_vals(df, m, "mean")
        if not len(x):
            return None
        if norm:
            ac, tw = seed_vals(df, "ac_cal", "mean"), seed_vals(df, "twap", "mean")
            if not len(ac) or not len(tw):
                return None
            x = (x - ac.mean()) / tw.mean()
        mats.append(x)
    n = min(len(v) for v in mats)
    return np.array([v[:n] for v in mats])


def day_level(cfg):
    rows, mats = [], {}
    for m, (lab, _, _) in METHODS.items():
        X = task_matrix(cfg, m)
        if X is None:
            continue
        mats[m] = X
        est, lo, hi = S.stratified_boot(X) if X.shape[1] > 1 else (S.iqm(X), S.iqm(X), S.iqm(X))
        raw = task_matrix(cfg, m, norm=False)
        rows.append({"Method": lab, "Seeds": X.shape[1], "Tasks": X.shape[0], "IQM normalised cost [95% CI]":
                     f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]", "Mean cost (hs)": f"{raw.mean():.2f}"})
        NUM.setdefault("day_level_iqm", {})[m] = {"iqm": est, "lo": lo, "hi": hi}
    tab = save_table(pd.DataFrame(rows), "T6_day_level_iqm",
                     "Day-level analysis: interquartile mean of the normalised cost (cost minus Almgren-Chriss, over "
                     "TWAP; lower is better) over 16 tasks (8 test and later-test days x training / held-out stocks), "
                     "stratified bootstrap over seeds (Agarwal et al. 2021).")
    pairs = [("stack_dr", "stack"), ("ac_lo_imb", "ac_cal"), ("ac_lo", "ac_cal"), ("ac_cal", "stack"),
             ("ppo_es", "stack"), ("ac_cem", "ac_cal"), ("brace", "stack"), ("stack_dr", "ac_cal")]
    prow = []
    for a, b in pairs:
        if a in mats and b in mats:
            pi = S.prob_improvement(mats[a], mats[b])
            hd = S.hierarchical_diff(mats[a], mats[b])
            prow.append({"Comparison": f"{METHODS[a][0]} vs {METHODS[b][0]}",
                         "P(lower cost) [95% CI]": f"{pi[0]:.2f} [{pi[1]:.2f}, {pi[2]:.2f}]",
                         "Difference, day x seed bootstrap [95% CI]": f"{hd[0]:+.3f} [{hd[1]:+.3f}, {hd[2]:+.3f}]"})
            NUM.setdefault("prob_improvement", {})[f"{a}_vs_{b}"] = {"pi": pi, "hier_diff": hd}
    save_table(pd.DataFrame(prow), "T7_probability_of_improvement",
               "Probability that the first method has the lower cost on a random task and seed, and the difference of "
               "normalised costs with a hierarchical (day, then seed) bootstrap.")
    return tab, mats


# ------------------------------------------------------------------ H8 activity part
def h8_activity(cfg):
    rows = []
    for names, assets in ((["v2_test"], cfg["data"]["train_assets"]), (["v2_heldout_test"], cfg["data"]["heldout_assets"])):
        df = sets_df(names)
        for tk in assets:
            a = df[(df.method == "ac_cal") & (df.asset == tk)].is_bps.values
            b = df[(df.method == "ac_lo_imb") & (df.asset == tk)].is_bps.values
            if not len(a) or not len(b):
                continue
            meta = json.load(open(DATA_PROC / f"meta_{tk}.json"))
            rate = meta["stats"]["by_split"]["train"]["events_per_sec"]
            rows.append({"stock": tk, "events_per_sec_train": rate, "gain_bps": float(a.mean() - b.mean()),
                         "lim_per_order": float(df[(df.method == "ac_lo_imb") & (df.asset == tk)].n_lim.mean())})
    d = pd.DataFrame(rows)
    if len(d) >= 4:
        rho = S.spearman_boot(d.events_per_sec_train.values, d.gain_bps.values)
        NUM["H8_activity"] = {"rho": rho, "n": len(d), "supported": bool(rho[0] > 0 and rho[1] > 0)}
    save_table(d.round(3), "T3b_H8_activity", "Cost gain of the imbalance-gated passive schedule over Almgren-Chriss "
               "per stock (test period, bps of the arrival price) against the stock's queue-reactive event rate on the "
               "training days.")
    return d


# ------------------------------------------------------------------ risk budget
def risk_budget():
    df = load("e8")
    rows = []
    if not len(df):
        return pd.DataFrame()
    for m in ["stack", "stack_dr", "ppo_es", "es", "ac_budget"]:
        x = df[df.method == m]
        if not len(x):
            continue
        shares = []
        for s, g in x.groupby("seed"):
            met = []
            for k, gk in g.groupby("kappa"):
                v = gk.is_hs.values
                rng = np.random.default_rng(0)
                ub = np.percentile([S.cvar(v[rng.integers(0, len(v), len(v))]) for _ in range(300)], 97.5)
                met.append(ub <= k)
            shares.append(100 * np.mean(met))
        rows.append({"Method": METHODS[m][0], "Seeds": len(shares), "Budget levels met (%)": f"{np.mean(shares):.0f}",
                     "Per seed (%)": ", ".join(f"{v:.0f}" for v in shares)})
        NUM.setdefault("risk_budget", {})[m] = float(np.mean(shares))
    return save_table(pd.DataFrame(rows), "T9_risk_budget", "Share of the 10 risk-budget levels at which the 95% "
                      "upper bound of the realised CVaR95 stays within the budget (criterion 90%).")


# ------------------------------------------------------------------ realism and compute
def realism_tables():
    out = {}
    p = RESULTS / "e01" / "stylised_distances.csv"
    if p.exists():
        d = pd.read_csv(p)
        cols = [c for c in ("log_dt", "depth_best", "imbalance", "returns_10s", "returns_1m", "size", "type_l1", "disc_auc") if c in d]
        g = d.groupby("family")[cols].mean().reset_index().round(3)
        out["e01"] = save_table(g, "T10a_realism_families", "Realism of every simulator family on the test days "
                                "(mean over the 16 stocks): scale-free Wasserstein-1 distances, L1 distance of event-type "
                                "shares and discriminator AUC (0.5 = indistinguishable).")
    p = RESULTS / "e01" / "heldout_ll.csv"
    if p.exists():
        d = pd.read_csv(p)
        out["ll"] = save_table(d.groupby("family").ll_per_event.mean().reset_index().round(3), "T10b_heldout_loglik",
                               "Held-out log-likelihood per event on the test days (mean over stocks).")
    p = RESULTS / "v2" / "realism_days.csv"
    if p.exists():
        d = pd.read_csv(p)
        cols = [c for c in ("log_dt", "depth_best", "imbalance", "returns_10s", "returns_1m", "size", "type_l1", "disc_auc") if c in d]
        g = d.groupby("calibration")[cols].mean().reset_index().round(3)
        out["days"] = save_table(g, "T10c_realism_by_day", "Realism by day: real event streams of each test and "
                                 "later-test day against queue-reactive simulators calibrated on that day, on the pooled "
                                 "period and on the training period (mean over days and stocks).")
        NUM["realism_by_day"] = g.set_index("calibration").to_dict(orient="index")
    return out


def compute_table():
    rows = []
    for f in sorted((RESULTS / "runs" / "train_hist").glob("*.json")):
        j = json.load(open(f))
        m = f.stem.split("@")[0]
        if m in METHODS:
            rows.append({"method": m, "time_sec": j.get("time_sec", np.nan)})
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    g = d.groupby("method").time_sec.agg(["count", "mean", "sum"]).reset_index()
    g["Method"] = g.method.map(lambda m: METHODS[m][0])
    g = g[["Method", "count", "mean", "sum"]].rename(columns={"count": "Runs", "mean": "Minutes per run", "sum": "GPU hours"})
    g["Minutes per run"] = (g["Minutes per run"] / 60).round(1)
    g["GPU hours"] = (g["GPU hours"] / 3600).round(2)
    NUM["compute_gpu_hours"] = float(g["GPU hours"].sum())
    return save_table(g, "T12_compute", "Training compute per method (wall-clock time of each run on its GPU slot).")


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e4df", "grid.linewidth": 0.6, "axes.edgecolor": "#8f8e88",
                         "axes.labelcolor": "#2d2c28", "xtick.color": "#5c5b56", "ytick.color": "#5c5b56",
                         "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 110, "lines.linewidth": 2})
    return plt


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")


def fig_cost_tail():
    plt = _plt()
    df = sets_df(["v2_test"])
    if not len(df):
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, (lab, c, mk) in METHODS.items():
        xm, xc = seed_vals(df, m, "mean"), seed_vals(df, m, "cvar")
        if not len(xm):
            continue
        ax.errorbar(xm.mean(), xc.mean(), xerr=(xm.std(ddof=1) if len(xm) > 1 else 0), yerr=(xc.std(ddof=1) if len(xc) > 1 else 0),
                    fmt=mk, color=PALETTE[c], ms=7, mec="white", mew=1, elinewidth=1, capsize=0, label=lab)
    ax.set_xlabel("Mean cost (half-spreads), test days")
    ax.set_ylabel("CVaR95 (half-spreads)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, "F1_cost_vs_tail_risk")
    plt.close(fig)


def fig_day_level(mats):
    plt = _plt()
    if not mats:
        return
    items = sorted(((m, S.stratified_boot(X) if X.shape[1] > 1 else (S.iqm(X),) * 3) for m, X in mats.items()),
                   key=lambda t: t[1][0])
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(items) + 1.0))
    for i, (m, (e, lo, hi)) in enumerate(items):
        c = PALETTE[METHODS[m][1]]
        ax.plot([lo, hi], [i, i], color=c, lw=4, solid_capstyle="round", alpha=0.45)
        ax.plot(e, i, METHODS[m][2], color=c, ms=7, mec="white", mew=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([METHODS[m][0] for m, _ in items])
    ax.axvline(0, color="#8f8e88", lw=1)
    ax.set_xlabel("IQM of normalised cost, (cost - AC) / TWAP; lower is better")
    _save(fig, "F2_day_level_iqm")
    plt.close(fig)


def fig_profiles(mats):
    plt = _plt()
    keep = [m for m in ("ac_cal", "ac_lo_imb", "stack", "stack_dr", "ppo_es", "ac_cem", "brace", "twap") if m in mats]
    if not keep:
        return
    allv = np.concatenate([mats[m].ravel() for m in keep])
    taus = np.linspace(np.percentile(allv, 1), np.percentile(allv, 99), 200)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    styles = ["-", "--", "-", "-", "--", ":", "-.", ":"]
    for m, ls in zip(keep, styles):
        ax.plot(taus, S.performance_profile(mats[m], taus), ls, color=PALETTE[METHODS[m][1]], label=METHODS[m][0])
    ax.set_xlabel("Normalised cost threshold tau")
    ax.set_ylabel("Share of (day, seed) runs with cost <= tau")
    ax.legend(fontsize=7)
    _save(fig, "F3_performance_profiles")
    plt.close(fig)


def fig_per_day(cfg):
    plt = _plt()
    rows = []
    for t in day_tasks(cfg):
        df = load(t)
        if not len(df):
            continue
        a, b = seed_vals(df, "stack_dr", "mean"), seed_vals(df, "stack", "mean")
        c, d = df[df.method == "ac_lo_imb"].sort_values("ep").is_hs.values, df[df.method == "ac_cal"].sort_values("ep").is_hs.values
        r = {"task": t.replace("v2_day", "")}
        if len(a) and len(b):
            r["dr"] = S.boot_diff(a, b, n=3000)
        if len(c) and len(c) == len(d):
            r["lo"] = S.paired_episode(c, d, n=3000)[:3]
        rows.append(r)
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 0.28 * len(rows) + 1.2), sharey=True)
    for ax, key, title, col in ((axes[0], "dr", "PPO day-randomised minus PPO", PALETTE[2]),
                                (axes[1], "lo", "AC passive + imbalance minus AC", PALETTE[4])):
        for i, r in enumerate(rows):
            if key in r:
                e, lo, hi = r[key]
                ax.plot([lo, hi], [i, i], color=col, lw=3, alpha=0.5, solid_capstyle="round")
                ax.plot(e, i, "o", color=col, ms=5, mec="white", mew=0.8)
        ax.axvline(0, color="#8f8e88", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Difference in mean cost (hs)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r["task"].replace("T_", "train stocks ").replace("H_", "held-out ") for r in rows], fontsize=7)
    _save(fig, "F4_per_day_differences")
    plt.close(fig)


def fig_h8(d):
    plt = _plt()
    if d is None or not len(d):
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.scatter(d.events_per_sec_train, d.gain_bps, s=36, color=PALETTE[4], edgecolor="white", linewidth=0.8, zorder=3)
    for _, r in d.iterrows():
        ax.annotate(r.stock, (r.events_per_sec_train, r.gain_bps), fontsize=7, xytext=(3, 3), textcoords="offset points",
                    color="#5c5b56")
    ax.axhline(0, color="#8f8e88", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Queue-reactive events per second, training days (log scale)")
    ax.set_ylabel("AC minus AC-passive-imbalance (bps)")
    _save(fig, "F5_H8_activity")
    plt.close(fig)


def fig_markets():
    plt = _plt()
    names = [("v2_untouched_test", "Untouched stocks, test"), ("v2_iex_test", "IEX, test"), ("v2_chix_test", "CHI-X Canada"),
             ("v2_crypto_test", "Crypto venues")]
    have = [(n, l) for n, l in names if len(load(n))]
    if not have:
        return
    keep = ["twap", "ac_cal", "ac_lo_imb", "stack", "stack_dr", "ppo_es", "ac_cem", "brace"]
    fig, axes = plt.subplots(1, len(have), figsize=(2.6 * len(have) + 1.5, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (n, l) in zip(axes, have):
        df = load(n)
        for i, m in enumerate(keep):
            x = seed_vals(df, m, "mean", "is_bps")
            if len(x):
                ax.plot(x.mean(), i, METHODS[m][2], color=PALETTE[METHODS[m][1]], ms=7, mec="white", mew=1)
                if len(x) > 1:
                    ax.plot([x.min(), x.max()], [i, i], color=PALETTE[METHODS[m][1]], lw=2, alpha=0.4)
        ax.set_title(l, fontsize=9)
        ax.set_xlabel("Mean cost (bps)")
    axes[0].set_yticks(range(len(keep)))
    axes[0].set_yticklabels([METHODS[m][0] for m in keep])
    _save(fig, "F6_extra_markets")
    plt.close(fig)


def fig_realism():
    plt = _plt()
    p = RESULTS / "v2" / "realism_days.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    feats = [c for c in ("log_dt", "depth_best", "imbalance", "returns_10s", "returns_1m", "size") if c in d]
    order = ["single day", "pooled period", "training period"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.26
    for j, cal in enumerate(order):
        g = d[d.calibration == cal]
        ax.bar(np.arange(len(feats)) + (j - 1) * w, [g[f].mean() for f in feats], width=w - 0.02,
               color=[PALETTE[2], PALETTE[0], PALETTE[1]][j], label=cal)
    ax.set_xticks(np.arange(len(feats)))
    ax.set_xticklabels(["inter-event time", "best-queue size", "imbalance", "10-s move", "60-s move", "event size"][:len(feats)],
                       fontsize=8)
    ax.set_ylabel("Wasserstein-1 distance to the real day (scale-free)")
    ax.legend(title="Simulator calibrated on", fontsize=7, title_fontsize=7)
    _save(fig, "F7_realism_by_day")
    plt.close(fig)


def fig_risk_budget():
    plt = _plt()
    df = load("e8")
    if not len(df):
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ks = sorted(df.kappa.unique())
    for m in ["stack", "stack_dr", "ppo_es", "es", "ac_budget"]:
        x = df[df.method == m]
        if not len(x):
            continue
        cv = [np.mean([S.cvar(g[g.kappa == k].is_hs.values) for _, g in x.groupby("seed")]) for k in ks]
        ax.plot(ks, cv, "-o", ms=4, color=PALETTE[METHODS[m][1]], label=METHODS[m][0],
                ls="--" if m in ("ppo_es", "ac_budget") else "-")
    ax.plot(ks, ks, color="#8f8e88", lw=1, label="budget")
    ax.set_xlabel("Risk budget kappa (hs)")
    ax.set_ylabel("Realised CVaR95 (hs)")
    ax.legend(fontsize=7)
    _save(fig, "F8_risk_budget")
    plt.close(fig)


def per_seed_summary():
    """Compact per (set, policy) summary of every stored evaluation (the essential results without raw episodes)."""
    rows = []
    for d in sorted(p for p in EP.iterdir() if p.is_dir()) if EP.exists() else []:
        for f in sorted(d.glob("*.parquet")):
            x = pd.read_parquet(f, columns=["is_hs", "is_bps", "n_lim", "n_mo", "kappa"])
            for k, g in x.groupby("kappa"):
                rows.append({"set": d.name, "run_id": f.stem, "method": f.stem.split("@")[0], "kappa": round(float(k), 4),
                             "n_episodes": len(g), "mean_hs": float(g.is_hs.mean()), "cvar95_hs": S.cvar(g.is_hs.values),
                             "mean_bps": float(g.is_bps.mean()), "limit_orders_per_order": float(g.n_lim.mean()),
                             "market_orders_per_order": float(g.n_mo.mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "per_seed_summary.csv", index=False)
    return out


# ------------------------------------------------------------------ main
def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# BRACE v2: results", "", "Generated by `python -m brace.v2report.build` from the stored episodes; rules in "
          "configs/v2_prereg.yaml; design in docs/DESIGN.md. Costs are implementation shortfall in half-spreads (hs, "
          "lower is better) unless marked bps; CVaR95 is the mean of the worst 5% of orders.", ""]
    regs = [("H_DR", "stack_dr", "stack", "seed", "T1_H_DR_day_randomisation",
             "H_DR: PPO with day randomisation against PPO (registered; seed-level, Holm over 6)."),
            ("H8", "ac_lo_imb", "ac_cal", "paired", "T2_H8_limit_orders",
             "H8: Almgren-Chriss with passive, imbalance-gated child orders against Almgren-Chriss (registered; paired "
             "episodes, Holm over 6)."),
            ("R1", "ac_cal", "stack", "seed", "T3_R1_AC_vs_PPO",
             "R1: calibrated Almgren-Chriss against PPO (replication of the stage-D claim)."),
            ("H8_lo", "ac_lo", "ac_cal", "paired", "T2b_AC_passive_vs_AC",
             "Almgren-Chriss with passive child orders (no imbalance gate) against Almgren-Chriss (descriptive)."),
            ("hybrid", "ppo_es", "stack", "seed", "T3b_hybrid_vs_PPO", "PPO then ES against PPO (replication of the N25 headline).")]
    for key, a, b, kind, fname, cap in regs:
        tab, sup, nb, nw, n = (seed_comparison if kind == "seed" else paired_comparison)(a, b, key)
        save_table(tab, fname, cap)
        md += [f"## {cap.split(':')[0]}", "", f"Better on {nb} of {n}, worse on {nw}; "
               f"{'supported' if sup else 'not supported'} under the registered rule (better on at least 3 of 6, not worse on the rest)."
               if key in ("H_DR", "H8") else f"Better on {nb} of {n}, worse on {nw}.", "", tab.to_markdown(index=False), ""]
    # R2: BRACE vs PPO transfer
    r2 = []
    for n in ("e5_knn", "e5_abm", "e5_gen"):
        df = load(n)
        xa, xb = seed_vals(df, "brace", "mean"), seed_vals(df, "stack", "mean")
        if len(xa) and len(xb):
            d, lo, hi = S.boot_diff(xa, xb)
            r2.append({"Set": n, "BRACE (hs)": fmt(xa.mean()), "PPO (hs)": fmt(xb.mean()), "diff": d, "lo": lo, "hi": hi, "p": S.welch_p(xa, xb)})
    df = sets_df(SETS_PRIMARY["held_out"])
    xa, xb = seed_vals(df, "brace", "mean"), seed_vals(df, "stack", "mean")
    if len(xa) and len(xb):
        d, lo, hi = S.boot_diff(xa, xb)
        r2.append({"Set": "held-out stocks", "BRACE (hs)": fmt(xa.mean()), "PPO (hs)": fmt(xb.mean()), "diff": d, "lo": lo, "hi": hi, "p": S.welch_p(xa, xb)})
    if r2:
        ph = S.holm([r["p"] for r in r2])
        for r, p in zip(r2, ph):
            r["Difference [95% CI]"] = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
            r["p (Holm)"] = fmt_p(p)
            r["Outcome"] = S.outcome(r["diff"], r["lo"], r["hi"], p)
        t = pd.DataFrame(r2)[["Set", "BRACE (hs)", "PPO (hs)", "Difference [95% CI]", "p (Holm)", "Outcome"]]
        save_table(t, "T4_R2_BRACE_transfer", "R2: constrained-adversary BRACE against PPO on unseen simulator families and held-out stocks.")
        NUM["R2"] = r2
        md += ["## R2: BRACE against PPO on unseen simulators and held-out stocks", "", t.to_markdown(index=False), ""]
    allm = save_table(all_methods_table(), "T5_all_methods", "Every method on the primary sets: mean cost over seeds "
                      "[95% bootstrap interval of the mean], CVaR95 and mean cost in bps.")
    md += ["## All methods", "", allm.to_markdown(index=False), ""]
    tday, mats = day_level(cfg)
    md += ["## Day-level analysis (days as tasks)", "", tday.to_markdown(index=False), ""]
    p = TAB / "T7_probability_of_improvement.csv"
    if p.exists():
        md += [pd.read_csv(p).to_markdown(index=False), ""]
    d8 = h8_activity(cfg)
    if "H8_activity" in NUM:
        r = NUM["H8_activity"]["rho"]
        md += ["## H8, activity part", "", f"Spearman correlation between training-day event rate and cost gain over "
               f"{NUM['H8_activity']['n']} stocks: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]; "
               f"{'supported' if NUM['H8_activity']['supported'] else 'not supported'}.", ""]
    t8 = sets_table(["e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size"],
                    ["KNN", "agent-based", "generative", "high volatility", "longer horizon", "larger order"],
                    "T8_unseen_and_shifts", "Mean cost (hs) on unseen simulator families and under shifts.")
    t8b = sets_table(["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"],
                     ["baseline", "observation noise", "latency", "missing levels", "activity x0.8", "activity x1.2"],
                     "T8b_perturbations", "Mean cost (hs) under perturbations (headline methods and schedules).")
    t11 = sets_table(["v2_untouched_test", "v2_untouched_oot", "v2_iex_test", "v2_iex_oot", "v2_chix_test", "v2_crypto_test"],
                     ["untouched, test", "untouched, later", "IEX, test", "IEX, later", "CHI-X", "crypto"],
                     "T11_extra_markets", "Mean cost (hs) on the evaluation-only markets (queue-reactive simulators "
                     "calibrated on each market's own days).")
    md += ["## Unseen simulators and shifts", "", t8.to_markdown(index=False), "", "## Perturbations", "",
           t8b.to_markdown(index=False), "", "## Extra markets", "", t11.to_markdown(index=False), ""]
    rb = risk_budget()
    if len(rb):
        md += ["## Risk-budget control", "", rb.to_markdown(index=False), ""]
    rt = realism_tables()
    for k, cap in (("e01", "Realism of simulator families"), ("ll", "Held-out log-likelihood"), ("days", "Realism by day")):
        if k in rt:
            md += [f"## {cap}", "", rt[k].to_markdown(index=False), ""]
    ct = compute_table()
    if len(ct):
        md += ["## Compute", "", ct.to_markdown(index=False), ""]
    for f in (fig_cost_tail, fig_risk_budget, fig_markets, fig_realism):
        f()
    fig_day_level(mats)
    fig_profiles(mats)
    fig_per_day(cfg)
    fig_h8(d8)
    ps = per_seed_summary()
    NUM["n_evaluations"] = int(len(ps))
    import sys
    from brace.v2report import extension as X        # amendments A6-A8 (descriptive extension)
    X.B = sys.modules[__name__]                        # same caches, tables and numbers when run as __main__
    md += [""] + X.report(cfg)
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print("V2_REPORT_DONE", len(list(TAB.glob("*.csv"))), "tables", len(list(FIG.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
