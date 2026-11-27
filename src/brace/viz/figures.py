"""Figures F1-F26 (PDF Section 6.1), generated only from stored experiment outputs.
Every function returns a status string; missing inputs are reported, never faked."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from brace.exp.analysis import M, nice, parse_rid
from brace.utils.common import DATA_PROC, RESULTS, load_json, save_json
from brace.viz import style as S
from brace.viz.style import CAT, GRID, INK, INK2, MUTED, SEQ_CMAP, DIV_CMAP

S.apply()


def _need(*paths):
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(str(p))


# ----------------------------------------------------------------------------- schematics
def _box(ax, x, y, w, h, title, body, fc="#f7f7f5", ec=INK2, hl=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc="#e7f0fb" if hl else fc, ec=CAT[0] if hl else ec, lw=1.2 if hl else 0.6))
    h_in = ax.figure.get_figheight() * ax.get_position().height        # offsets in physical inches
    ax.text(x + 0.012, y + h - 0.05 / h_in, title, fontsize=7.0, weight="bold", color=INK, va="top")
    ax.text(x + 0.012, y + h - 0.19 / h_in, body, fontsize=5.9, color=INK2, va="top", linespacing=1.3)


def _arrow(ax, a, b, txt=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=1, shrinkB=1))
    if txt:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.012, txt, fontsize=5.8, color=INK2, ha="center")


def f01():
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 4.4))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _box(ax, 0.01, 0.84, 0.57, 0.14, "Market data", "LOBSTER Nasdaq sample day (5 stocks): only the train split calibrates\nTardis Coinbase SOL-USD: held out for the market-shift test")
    _box(ax, 0.61, 0.84, 0.38, 0.14, "Published impact studies", "square-root law, delta in [0.4, 0.7]\nToth 2011; Bucci 2019; Sato-Kanazawa 2025")
    _box(ax, 0.01, 0.61, 0.30, 0.16, "QR core", "intensities per queue size\ntheta, theta_reinit, c_stab fitted to\nvolatility and best-queue size")
    _box(ax, 0.34, 0.61, 0.24, 0.16, "Residual g (GRU)", "O(1) per event\nMLE on anonymous trades\nbounded: b tanh(g)")
    _box(ax, 0.61, 0.61, 0.38, 0.16, "Constraint set G(eps, K)", "eps: block bootstrap of the fit\nimpact band; no round-trip arbitrage")
    _box(ax, 0.01, 0.33, 0.43, 0.19, "Adversarial market", "lambda = lambda_QR exp(b tanh(g + psi Phi))\nPhi ascends policy CVaR inside G(eps, K)\nscore-function gradients", hl=True)
    _box(ax, 0.56, 0.33, 0.43, 0.19, "Execution policy", "logits l0 + b_pi tanh(Delta(h, beta, kappa, c, nu))\nswitching belief; critic V(h, s)\nCVaR Lagrangian with lambda(kappa)")
    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.24, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc="#fbfbfa", ec=INK2, lw=0.6))
    ax.text(0.025, 0.225, "Evaluation on the test split, policies frozen", fontsize=7.2, weight="bold", color=INK, va="top")
    for i, (t, b) in enumerate((("Held-out families", "KNN, agent-based market,\nunconstrained generative"),
                                ("Transfer regret", "Delta(M -> M') matrix (E5)\nplus absolute IS and CVaR"),
                                ("Exploitation tests", "injected artifacts (E6)\ndetector AUROC"))):
        _box(ax, 0.03 + i * 0.325, 0.03, 0.30, 0.14, t, b)
    for a, b in (((0.15, 0.84), (0.15, 0.77)), ((0.46, 0.84), (0.46, 0.77)), ((0.80, 0.84), (0.80, 0.77)),
                 ((0.15, 0.61), (0.15, 0.52)), ((0.46, 0.61), (0.36, 0.52)), ((0.80, 0.61), (0.42, 0.50)),
                 ((0.775, 0.33), (0.775, 0.25))):
        _arrow(ax, a, b)
    _arrow(ax, (0.56, 0.45), (0.44, 0.45), "orders")
    _arrow(ax, (0.44, 0.38), (0.56, 0.38), "events")
    S.save(fig, "F01_framework")
    return "ok"


def f02():
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 2.4))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _box(ax, 0.01, 0.55, 0.22, 0.4, "QR core", "lambda_j^QR(n_i)\nper type, queue level,\nsize n (AES units)")
    _box(ax, 0.26, 0.55, 0.22, 0.4, "Residual g_phi", "GRU over events\n(type, size, wait, book)\n+ head on current state")
    _box(ax, 0.51, 0.55, 0.22, 0.4, "Bound", "exp(b tanh(g_hat + psi Phi))\n|log-residual| <= b")
    _box(ax, 0.76, 0.55, 0.23, 0.4, "Adversary update", "maximise policy CVaR;\nscore-function gradient\nthrough event log-lik.", hl=True)
    for i, (t, b) in enumerate((("Held-out likelihood", "l_val(g) >= l_val(g_hat) - eps"),
                                ("Impact band", "I_g(phi) in [I_lo, I_hi]"),
                                ("No round trip", "RT_g >= 0"), ("Bound b", "||g||_inf <= b"))):
        _box(ax, 0.01 + i * 0.25, 0.04, 0.23, 0.32, t, b)
    for x in (0.23, 0.48, 0.73):
        _arrow(ax, (x, 0.75), (x + 0.03, 0.75))
    for i in range(4):
        _arrow(ax, (0.12 + i * 0.25, 0.36), (0.87, 0.55))
    S.save(fig, "F02_simulator_adversary")
    return "ok"


def f03():
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 2.3))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _box(ax, 0.01, 0.55, 0.21, 0.4, "Observation h_k", "time, inventory, book,\nflow, accrued cost c_k,\nkappa, nu, asset info")
    _box(ax, 0.25, 0.55, 0.22, 0.4, "Frozen prior l0", "AWR over TWAP, VWAP,\nPOV, AC, placement experts\n+ 2% uniform floor")
    _box(ax, 0.25, 0.05, 0.22, 0.4, "Belief beta_k", "neural HMM filter\nlearned Markov transitions\nexact marginal likelihood")
    _box(ax, 0.52, 0.30, 0.22, 0.4, "Bounded residual", "logits =\nl0 + b_pi tanh(Delta)", hl=True)
    _box(ax, 0.78, 0.55, 0.21, 0.4, "Critic V(h, s)", "history + privileged\nsimulator state\n(unbiased asymmetric)")
    _box(ax, 0.78, 0.05, 0.21, 0.4, "Multiplier", "piecewise-linear in kappa\nPID dual ascent\nnu(kappa) tracks VaR")
    _arrow(ax, (0.21, 0.75), (0.25, 0.75)); _arrow(ax, (0.21, 0.6), (0.25, 0.3))
    _arrow(ax, (0.47, 0.75), (0.52, 0.6)); _arrow(ax, (0.47, 0.25), (0.52, 0.4))
    _arrow(ax, (0.74, 0.5), (0.78, 0.75)); _arrow(ax, (0.74, 0.45), (0.78, 0.25))
    S.save(fig, "F03_policy_architecture")
    return "ok"


# ----------------------------------------------------------------------------- data
def f04():
    rows = []
    for tk in ["INTC", "MSFT", "AAPL", "AMZN", "GOOG", "SOLUSD"]:
        p = DATA_PROC / f"meta_{tk}.json"
        if p.exists():
            j = load_json(p)
            rows.append({**j["meta"], **j["stats"]})
    D = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.4))
    role = {"INTC": "train", "AAPL": "train", "GOOG": "train", "MSFT": "held-out asset", "AMZN": "held-out asset",
            "SOLUSD": "held-out market"}
    cols = {"train": CAT[0], "held-out asset": CAT[1], "held-out market": CAT[2]}
    for _, r in D.iterrows():
        ax.scatter(r.median_spread_ticks, r.events_per_sec, s=36, marker="s" if r.large_tick else "o",
                   color=cols[role[r.ticker]], edgecolor="white", lw=1.0, zorder=3)
        off = {"INTC": (5, -9), "MSFT": (5, 3)}.get(r.ticker, (4, 3))
        ax.annotate(r.ticker, (r.median_spread_ticks, r.events_per_sec), xytext=off, textcoords="offset points",
                    fontsize=6.3, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Median spread (ticks, log)"); ax.set_ylabel("QR events per second (log)")
    for k, c in cols.items():
        ax.scatter([], [], color=c, s=20, label=k)
    ax.scatter([], [], marker="s", color=MUTED, s=20, label="large tick"); ax.scatter([], [], marker="o", color=MUTED, s=20, label="small tick")
    ax.legend(loc="lower left", ncol=2)
    ax.set_title("Asset universe and roles")
    S.save(fig, "F04_asset_universe")
    return "ok"


def f05():
    from brace.data.lobster import load_events
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE, 2.0))
    for i, (col, lab, fn) in enumerate((("q0", "Best-bid depth (AES units)", None), ("t", "log10 inter-arrival (s)", "dt"),
                                         ("imb", "L1 imbalance", "imb"))):
        ax = axes[i]
        for j, sp in enumerate(("train", "val", "test")):
            vals = []
            for tk in ("INTC", "AAPL", "GOOG"):
                ev, meta, _ = load_events(tk)
                sub = ev[(ev.split == sp) & (ev.tix >= 0)]
                if fn == "dt":
                    vals.append(np.log10(np.clip(np.diff(sub.t.values), 1e-6, None)))
                elif fn == "imb":
                    b, a = sub.q0.values, sub.q3.values
                    vals.append((b - a) / np.maximum(b + a, 1e-9))
                else:
                    vals.append(sub.q0.values / meta.aes)
            x = np.sort(np.concatenate(vals))
            ax.plot(x, np.linspace(0, 1, len(x)), color=CAT[j], lw=1.2, label=sp)
        ax.set_xlabel(lab)
        if i == 0:
            ax.set_ylabel("ECDF"); ax.set_xlim(0, 80); ax.legend()
    fig.suptitle("Distribution shift between intraday splits (training assets)", fontsize=8, y=1.02)
    S.save(fig, "F05_split_shift")
    return "ok"


# ----------------------------------------------------------------------------- E1/E2/E3
FAM_LABEL = {"qr": "QR", "hawkes": "QR-Hawkes", "sdhawkes": "sd-Hawkes", "mdqr": "MDQR-lite", "qrr": "QR-R",
             "gen": "Generative", "knn": "KNN", "abm": "Agent-based"}


def f06():
    p = RESULTS / "e01" / "stylised_distances.csv"
    _need(p)
    D = pd.read_csv(p)
    stats = ["log_dt", "depth_best", "imbalance", "returns_1m", "size", "type_l1"]
    lab = {"log_dt": "inter-arrival", "depth_best": "best depth", "imbalance": "imbalance", "returns_1m": "1-min returns",
           "size": "event size", "type_l1": "event mix (L1)"}
    fams = [f for f in FAM_LABEL if f in set(D.family)]
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 2.5))
    w = 0.8 / len(fams)
    for i, f in enumerate(fams):
        for k, s_ in enumerate(stats):
            x = D[D.family == f][s_].values
            m = np.nanmean(x)
            lo, hi = np.nanmin(x), np.nanmax(x)
            xpos = k - 0.4 + (i + 0.5) * w
            ax.plot([xpos, xpos], [lo, hi], color=CAT[i], lw=0.8)
            ax.plot(xpos, m, "o", color=CAT[i], ms=3.5, mec="white", mew=0.6, label=FAM_LABEL[f] if k == 0 else None)
    ax.set_xticks(range(len(stats))); ax.set_xticklabels([lab[s_] for s_ in stats])
    ax.set_ylabel("Distance to real test data\n(W1 on standardised values; lower is better)")
    ax.legend(ncol=4, loc="upper left", fontsize=6.3)
    ax.set_title("On-manifold fidelity by statistic (dot: mean over 5 assets; whisker: asset range)")
    S.save(fig, "F06_fidelity")
    return "ok"


def f07():
    p = RESULTS / "e02" / "impact_curves.csv"
    _need(p)
    D = pd.read_csv(p)
    band = load_json(RESULTS / "e02" / "decay_band.json")["band"]
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.6))
    ax.fill_between(band["phi"], band["lo"], band["hi"], color="#e4e3df", label="published band", lw=0)
    for i, f in enumerate([f for f in FAM_LABEL if f in set(D.family)]):
        d = D[(D.family == f) & (D.kind == "twap")]
        ax.plot(d.phi, d.impact.clip(lower=1e-4), "-o", color=CAT[i], ms=3, lw=1.1, label=FAM_LABEL[f])
    x = np.array(band["phi"])
    ax.plot(x, 0.6 * np.sqrt(x / x[0]) * np.sqrt(x[0]), ls="--", color=INK2, lw=0.8, label="slope 1/2")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Volume fraction Q / V_D"); ax.set_ylabel("Impact / sigma_D")
    ax.legend(fontsize=5.8, ncol=2)
    ax.set_title("Synthetic TWAP meta-order impact")
    S.save(fig, "F07_impact_vs_size")
    return "ok"


def f08():
    p = RESULTS / "e02" / "decay_band.json"
    _need(p)
    dec = load_json(p)["decay"]
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.3))
    fams = [f for f in FAM_LABEL if any(d["family"] == f for d in dec)]
    for i, f in enumerate(fams):
        d = [x for x in dec if x["family"] == f and abs(x["phi"] - 0.003) < 1e-9]
        if d:
            y = d[0]["path"]
            ax.plot(np.arange(len(y)) * 0.1, y, "-o", ms=2.5, color=CAT[i], label=FAM_LABEL[f])
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel("Time after completion / execution duration"); ax.set_ylabel("Impact / peak impact")
    ax.legend(ncol=2, fontsize=5.8); ax.set_title("Impact decay after a phi = 0.003 meta-order")
    S.save(fig, "F08_impact_decay")
    return "ok"


def f09():
    files = sorted((RESULTS / "e03").glob("*.json"))
    if not files:
        raise FileNotFoundError("e03")
    R = pd.DataFrame([load_json(f) for f in files])
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.6))
    for i, (v, lab) in enumerate((("likelihood", "likelihood-only (as written)"), ("knowledge", "knowledge-only"),
                                  ("revised", "likelihood + knowledge (revised)"))):
        d = R[(R.variant == v)].sort_values("eps_mult")
        if d.empty:
            continue
        x = d.ll_drop_train_assets.values / np.maximum(d.eps_train_assets.values, 1e-9)
        y = d.harm_mean_hs.values
        ax.plot(x, y, "-o", color=CAT[i], label=lab, ms=3.5, mec="white", mew=0.6)
        for xx, yy, (lo, hi) in zip(x, y, d.harm_ci):
            ax.plot([xx, xx], [lo, hi], color=CAT[i], lw=0.7)
        for xx, yy, e, b in zip(x, y, d.eps_mult, d.b):
            ax.annotate(f"{e:g}eps" + ("" if b < 2 else ", b=8"), (xx, yy), xytext=(3, 2), textcoords="offset points",
                        fontsize=5.3, color=INK2)
    ax.axvline(1.0, color=INK2, ls="--", lw=0.7)
    ax.text(1.02, ax.get_ylim()[1] * 0.95, "LL drop = eps", fontsize=5.8, color=INK2, va="top")
    ax.set_xlabel("Validation log-lik. drop / eps (realism loss)")
    ax.set_ylabel("Cost increase for nominal policy (hs)")
    ax.legend(fontsize=5.8); ax.set_title("Harm-plausibility frontier of adversaries")
    S.save(fig, "F09_harm_plausibility")
    return "ok"


# ----------------------------------------------------------------------------- E5/E6
def f10():
    p = M / "e05_matrix.csv"
    _need(p)
    C = pd.read_csv(p)
    rows = ["stack@qr", "stack@hawkes", "stack@mdqr", "stack@gen", "stack@qrr", "ppo_dr@qrr", "mopo@qrr", "a3@qrr",
            "a4@qrr", "rambo@qrr", "brace_lik@qrr", "brace@qrr"]
    rows = [r for r in rows if r in set(C.group)]
    cols = ["qr", "hawkes", "sdhawkes", "mdqr", "qrr", "knn", "abm", "gen"]
    cols = [c for c in cols if c in set(C.test_family)]
    Mx = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = C[(C.group == r) & (C.test_family == c)].regret
            if len(v):
                Mx[i, j] = v.iloc[0]
    tests = pd.read_csv(M / "e05_cell_tests.csv") if (M / "e05_cell_tests.csv").exists() else None
    fig, ax = plt.subplots(figsize=(S.DOUBLE * 0.8, 3.2))
    vmax = np.nanpercentile(np.abs(Mx), 95)
    im = ax.imshow(Mx, cmap=SEQ_CMAP, vmin=0, vmax=max(vmax, 1e-3), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(Mx[i, j]):
                sig = ""
                if tests is not None:
                    t = tests[(tests.group == rows[i]) & (tests.test_family == cols[j])]
                    if len(t) and t.p_bh.notna().any() and t.p_bh.iloc[0] < 0.05:
                        sig = "*"
                ax.text(j, i, f"{Mx[i, j]:.2f}{sig}", ha="center", va="center", fontsize=5.6,
                        color="white" if Mx[i, j] > 0.6 * vmax else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([FAM_LABEL[c] for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([nice(r + "_s0") for r in rows])
    ax.axvline(cols.index("knn") - 0.5 if "knn" in cols else len(cols), color=INK, lw=1.0)
    ax.grid(False)
    ax.set_xlabel("Test simulator family (right of the line: held out)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03); cb.set_label("Mean transfer regret (hs)")
    ax.set_title("Transfer-regret matrix (* BH-adjusted p < 0.05 vs BRACE revised)")
    S.save(fig, "F10_regret_matrix")
    return "ok"


def f11():
    p = M / "e05_summary.csv"
    _need(p)
    Sx = pd.read_csv(p).sort_values("heldout_regret")
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.8), sharey=True)
    y = np.arange(len(Sx))
    cols = [S.HIGHLIGHT if g == "brace@qrr" else MUTED for g in Sx.group]
    axes[0].hlines(y, Sx.ci_lo, Sx.ci_hi, color=cols, lw=1.0)
    axes[0].scatter(Sx.heldout_regret, y, color=cols, s=14, zorder=3)
    axes[0].set_yticks(y); axes[0].set_yticklabels(Sx.name)
    axes[0].set_xlabel("Held-out mean regret (hs; 95% CI over seeds)")
    axes[0].set_title("(a) robustness")
    E4 = pd.read_csv(M / "e04_main.csv") if (M / "e04_main.csv").exists() else None
    if E4 is not None:
        m = Sx.merge(E4[["group", "mean_hs", "mean_hs_ci_lo", "mean_hs_ci_hi"]], on="group", how="left")
        axes[1].hlines(y, m.mean_hs_ci_lo, m.mean_hs_ci_hi, color=cols, lw=1.0)
        axes[1].scatter(m.mean_hs, y, color=cols, s=14, zorder=3)
        h2 = load_json(M / "e05_H2.json") if (M / "e05_H2.json").exists() else {}
        nom = E4[E4.group == "stack@qrr"]
        if len(nom):
            x0 = nom.mean_hs.iloc[0]
            axes[1].axvspan(x0 - 0.25, x0 + 0.25, color="#e4e3df", lw=0, label="TOST margin around nominal")
            axes[1].legend(fontsize=5.8, loc="lower right")
    axes[1].set_xlabel("In-distribution mean IS (hs; test-period QR-R)")
    axes[1].set_title("(b) nominal cost")
    S.save(fig, "F11_regret_vs_cost")
    return "ok"


def f12():
    p = M / "e06_policies.csv"
    _need(p)
    D = pd.read_csv(p)
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.6))
    A = pd.read_csv(M / "e06_auroc.csv")
    for i, s_ in enumerate([c for c in D.columns if c.startswith("sig_")]):
        ok = D[s_].notna()
        if D.label[ok].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(D.label[ok], D[s_][ok])
        auc = A[(A.signal == s_) & (A.subset == "all")].auroc
        ax.plot(fpr, tpr, color=CAT[i], lw=1.3, label=f"{s_[4:].replace('_', ' ')} (AUROC {auc.iloc[0]:.2f})")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.7)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.legend(fontsize=5.8, loc="lower right"); ax.set_title("Detecting simulator exploitation")
    S.save(fig, "F12_detection_roc")
    return "ok"


def f13():
    p = M / "e06_policies.csv"
    _need(p)
    D = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.4))
    arts = ["clean", "instant_refill", "stale_price", "deterministic_flow", "deep_fill"]
    for i, m in enumerate(("stack", "ppo_mv", "a11")):
        d = D[D.method == m]
        x = [arts.index(a) + (i - 1) * 0.22 for a in d.artifact]
        ax.scatter(x, d.drop_hs, color=CAT[i], s=14, label={"stack": "BRACE stack (nominal)", "ppo_mv": "Rec. PPO", "a11": "A11"}[m])
    ax.axhline(0.25, color=INK2, ls="--", lw=0.7)
    ax.text(4.3, 0.27, "label threshold", fontsize=5.6, color=INK2, ha="right")
    ax.set_xticks(range(len(arts))); ax.set_xticklabels([a.replace("_", "\n") for a in arts], fontsize=6)
    ax.set_ylabel("Cost increase when artifact removed (hs)")
    ax.legend(fontsize=5.8); ax.set_title("Anatomy of exploitation: performance that disappears")
    S.save(fig, "F13_exploitation_anatomy")
    return "ok"


# ----------------------------------------------------------------------------- E7/E8/E9/E10
def f14():
    p = M / "e08_points.csv"
    _need(p)
    T = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.7))
    groups = [("brace", "", "BRACE revised (kappa-cond.)", S.HIGHLIGHT, "-o"),
              ("stack", "", "Stack nominal (kappa-cond.)", CAT[2], "-s"),
              ("stack", "kappa", "Per-kappa policies", CAT[1], "D"),
              ("acfront", "", "Almgren-Chriss frontier", CAT[6], "--^"),
              ("ppo_mv", "eta", "Mean-variance RL", CAT[3], "v")]
    for meth, tagp, lab, c, mk in groups:
        d = T[(T.method == meth) & (T.tag.fillna("").str.startswith(tagp) if tagp else (T.tag.fillna("") == "") | (meth == "acfront"))]
        if d.empty:
            continue
        g = d.groupby("kappa" if meth in ("brace", "stack") and not tagp else "run_id")[["cvar95_hs", "mean_hs"]].mean().sort_values("cvar95_hs")
        ax.plot(g.cvar95_hs, g.mean_hs, mk, color=c, ms=3.5, lw=1.0, label=lab, mec="white", mew=0.5)
    ax.set_xlabel("CVaR_0.95 of IS (hs)"); ax.set_ylabel("Mean IS (hs)")
    ax.legend(fontsize=5.8); ax.set_title("Cost-risk frontier (test-period QR-R)")
    S.save(fig, "F14_cost_risk_frontier")
    return "ok"


def f15():
    p = M / "e08_points.csv"
    _need(p)
    T = pd.read_csv(p)
    d = T[(T.method == "brace") & (T.tag.fillna("") == "")]
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.4))
    g = d.groupby("kappa").agg(c=("cvar95_hs", "mean"), ub=("cvar95_ub", "max")).reset_index()
    ax.vlines(g.kappa, g.c, g.ub, color=S.HIGHLIGHT, lw=1.0)
    ax.scatter(g.kappa, g.c, color=S.HIGHLIGHT, s=12, zorder=3, label="realised CVaR (mean over seeds)")
    lim = [min(g.kappa.min(), g.c.min()) * 0.95, max(g.kappa.max(), g.ub.max()) * 1.05]
    ax.plot(lim, lim, color=INK2, ls="--", lw=0.7, label="CVaR = kappa")
    ax.set_xlabel("Risk budget kappa (hs)"); ax.set_ylabel("Realised CVaR_0.95 (hs) and upper 95% bound")
    ax.legend(fontsize=5.8); ax.set_title("Constraint satisfaction across budgets")
    S.save(fig, "F15_constraint_satisfaction")
    return "ok"


def f16_f17():
    files = sorted((RESULTS / "episodes" / "e7").glob("*_s0_trace.npz"))
    if not files:
        raise FileNotFoundError("e7 traces")
    fig, ax = plt.subplots(figsize=(S.DOUBLE, 2.2))
    ref = np.load(files[0])
    Z = ref["z"]
    b = int(np.argmax((np.diff(Z, axis=1) != 0).sum(1)))
    ax.step(np.arange(Z.shape[1]), Z[b] == 2, where="post", color=MUTED, lw=2.5, alpha=0.5, label="true: stressed regime")
    for i, f in enumerate(files):
        tag = parse_rid(f.name.replace("_trace.npz", ""))["tag"]
        z = np.load(f)
        if tag == "bel_oracle":
            ax.plot(z["oracle"][b, :, 2], "-o", color=CAT[0], ms=2.5, label="exact filter P(stressed)")
        elif tag == "bel_switching" and z["belief"].shape[-1] == 3:
            Bl = z["belief"][b]
            k = int(np.argmax([np.corrcoef(Bl[:, r], z["z"][b] == 2)[0, 1] if Bl[:, r].std() > 0 else -1 for r in range(3)]))
            ax.plot(Bl[:, k], "-s", color=CAT[1], ms=2.5, label="switching belief (matched state)")
    ax.set_xlabel("Decision epoch"); ax.set_ylabel("Probability")
    ax.legend(fontsize=5.8, ncol=3); ax.set_title("Belief tracking around regime switches (one episode)")
    S.save(fig, "F16_belief_tracking")
    p = M / "e07_per_seed.csv"
    _need(p)
    T = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.4))
    order = ["bel_oracle", "bel_switching", "bel_varibad", "bel_none", "mem"]
    labs = {"bel_oracle": "exact filter (A2)", "bel_switching": "switching belief", "bel_varibad": "VariBAD",
            "bel_none": "recurrent, no belief", "mem": "memoryless"}
    for i, t in enumerate(order):
        d = T[T.tag == t]
        if d.empty:
            continue
        ax.errorbar(i, d.post_switch_cost_hs.mean(), yerr=d.post_switch_cost_hs.std() if len(d) > 1 else 0,
                    fmt="o", color=CAT[i], ms=4, capsize=0, lw=1)
        ax.scatter([i] * len(d), d.post_switch_cost_hs, color=CAT[i], s=6, alpha=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labs[t] for t in order], rotation=20, ha="right")
    ax.set_ylabel("Cost per epoch after a switch (hs)"); ax.set_title("Cost after a regime switch")
    S.save(fig, "F17_post_switch_cost")
    return "ok"


def f18():
    p = M / "e10_curves.csv"
    _need(p)
    C = pd.read_csv(p)
    kr = load_json(RESULTS / "prior" / "kappa_range.json")
    best = min(v["mean_hs"] for v in kr["experts"].values())
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.5))
    for i, (v, d) in enumerate(C.groupby("variant")):
        g = d.groupby("iteration").mean_hs
        m = g.apply(lambda x: np.mean(np.sort(x)[len(x) // 4: max(len(x) // 4 + 1, 3 * len(x) // 4)]))
        lo, hi = g.min(), g.max()
        x = m.index * 1024 * 10 / 1e3
        ax.plot(x, m.values, color=S.HIGHLIGHT if v == "residual b=2" else CAT[1 + i % 7], lw=1.2, label=v)
        ax.fill_between(x, lo.values, hi.values, color=S.HIGHLIGHT if v == "residual b=2" else CAT[1 + i % 7], alpha=0.12, lw=0)
    ax.axhline(best, color=INK2, ls="--", lw=0.8, label="best expert")
    ax.set_xlabel("Environment decisions (thousands)"); ax.set_ylabel("Training mean IS (hs; IQM, band = seed range)")
    ax.legend(fontsize=5.6, ncol=2); ax.set_title("Sample efficiency of prior variants")
    S.save(fig, "F18_sample_efficiency")
    return "ok"


def f19():
    p = M / "e11_ablations.csv"
    _need(p)
    T = pd.read_csv(p)
    T = T[T.d_mean_hs.notna()].iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.18 * len(T) + 0.8), sharey=True)
    for ax, (c, lab) in zip(axes, (("d_mean_hs", "Change in mean IS (hs)"), ("d_heldout_regret_hs", "Change in held-out regret (hs)"))):
        if c not in T:
            continue
        y = np.arange(len(T))
        ax.hlines(y, T[c + "_lo"], T[c + "_hi"], color=CAT[0], lw=1)
        ax.scatter(T[c], y, color=CAT[0], s=10, zorder=3)
        ax.axvline(0, color=INK, lw=0.6)
        ax.axvspan(-0.1, 0.1, color="#e4e3df", lw=0)
        ax.set_xlabel(lab)
    axes[0].set_yticks(np.arange(len(T))); axes[0].set_yticklabels([f"{a}  {b}" for a, b in zip(T.id, T.change)], fontsize=6)
    fig.suptitle("Ablations: change vs reference (positive = worse; band = practical threshold)", fontsize=8)
    S.save(fig, "F19_ablations")
    return "ok"


def f20():
    p = M / "e12_oat.csv"
    _need(p)
    T = pd.read_csv(p)
    T = T[T.param != "base"].sort_values("d_mean_hs")
    fig, ax = plt.subplots(figsize=(S.SINGLE, 0.16 * len(T) + 0.9))
    y = np.arange(len(T))
    ax.barh(y, T.d_mean_hs, color=[CAT[7] if v > 0 else CAT[0] for v in T.d_mean_hs], height=0.6)
    ax.set_yticks(y); ax.set_yticklabels(T.param)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("Change in validation mean IS vs base (hs)")
    sob = M / "e12_sobol.csv"
    ax.set_title("One-at-a-time sensitivity (BRACE revised, seed 0)")
    S.save(fig, "F20_sensitivity")
    if sob.exists():
        So = pd.read_csv(sob)
        fig, ax = plt.subplots(figsize=(S.SINGLE, 1.8))
        ax.bar(So.param, So.ST, color=CAT[0], width=0.6, label="total effect S_T")
        ax.bar(So.param, So.S1, color=CAT[1], width=0.35, label="first order S_1")
        ax.set_ylabel("Sobol index"); ax.legend(fontsize=5.8); ax.set_title("Sobol indices (evaluation-time parameters)")
        S.save(fig, "F20b_sobol")
    return "ok"


def f21():
    p = M / "e13_robustness.csv"
    _need(p)
    T = pd.read_csv(p)
    fams = {"noise": ("obs noise sd", [0, 0.05, 0.2]), "lat": ("latency (events)", [0, 10, 50]),
            "scale": ("intensity scale", [0.8, 1.0, 1.2])}
    fig, axes = plt.subplots(1, 3, figsize=(S.DOUBLE, 2.2), sharey=True)
    groups = list(T.group.unique())
    for ax, (k, (lab, xs)) in zip(axes, fams.items()):
        for gi, g in enumerate(groups):
            vals = []
            for x in xs:
                key = "base" if (k != "scale" and x == 0) or (k == "scale" and x == 1.0) else f"{k}{x:g}"
                d = T[(T.group == g) & (T.perturbation == key)]
                vals.append(d.mean_hs.mean() if len(d) else np.nan)
            ax.plot(xs, vals, "-o", ms=2.5, color=S.HIGHLIGHT if g == "brace@qrr" else CAT[1 + gi % 7], label=nice(g + "_s0"))
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Mean IS (hs)")
    axes[0].legend(fontsize=5.4)
    fig.suptitle("Robustness to noisy, delayed and mis-calibrated inputs", fontsize=8)
    S.save(fig, "F21_robustness")
    return "ok"


def f22():
    p = M / "e09_generalisation.csv"
    _need(p)
    T = pd.read_csv(p)
    axes_ = list(T.axis.unique())
    groups = list(T.group.unique())
    fig, ax = plt.subplots(figsize=(S.DOUBLE * 0.75, 2.4))
    w = 0.8 / max(len(groups), 1)
    for gi, g in enumerate(groups):
        d = T[T.group == g].set_index("axis").reindex(axes_)
        x = np.arange(len(axes_)) - 0.4 + (gi + 0.5) * w
        c = S.HIGHLIGHT if g == "brace@qrr" else CAT[1 + gi % 7]
        ax.vlines(x, d.ci_lo, d.ci_hi, color=c, lw=0.9)
        ax.scatter(x, d.regret, color=c, s=10, label=nice(g + "_s0"), zorder=3)
    ax.axhline(1.0, color=INK2, ls="--", lw=0.7)
    ax.text(len(axes_) - 0.5, 1.03, "threshold", fontsize=5.6, color=INK2, ha="right")
    ax.set_xticks(range(len(axes_))); ax.set_xticklabels(axes_)
    ax.set_ylabel("Regret to in-distribution oracle (hs)"); ax.legend(fontsize=5.5, ncol=2)
    ax.set_title("Generalisation by held-out axis")
    S.save(fig, "F22_generalisation")
    return "ok"


def f23():
    p = RESULTS / "e23_policy_map.json"
    _need(p)
    J = load_json(p)
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE * 0.8, 2.3))
    for ax, key, lab in ((axes[0], "participation", "Mean participation u"), (axes[1], "limit_share", "Share of limit orders")):
        A = np.array(J[key], dtype=float)
        im = ax.imshow(A, origin="lower", cmap=SEQ_CMAP, aspect="auto", extent=[0, 1, 0, 1])
        ax.set_xlabel("Time elapsed (fraction)"); ax.set_ylabel("Inventory remaining (fraction)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.05).set_label(lab)
    fig.suptitle("What BRACE revised learned (test-period QR-R)", fontsize=8)
    S.save(fig, "F23_policy_map")
    return "ok"


def f24():
    p = RESULTS / "e24_adversary_map.json"
    _need(p)
    J = load_json(p)
    A = np.array(J["delta"], dtype=float)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.3))
    v = np.nanmax(np.abs(A))
    im = ax.imshow(A, origin="lower", cmap=DIV_CMAP, vmin=-v, vmax=v, aspect="auto",
                   extent=[J["flow"][0], J["flow"][-1], J["depth"][0], J["depth"][-1]])
    ax.grid(False)
    ax.set_xlabel("Recent signed trade flow (AES units; <0 = selling)"); ax.set_ylabel("Best-bid depth (AES units)")
    fig.colorbar(im, ax=ax, fraction=0.05).set_label("Adversarial change of log L_bid1 rate")
    ax.set_title("What the adversary changes")
    S.save(fig, "F24_adversary_map")
    return "ok"


def f25():
    p = RESULTS / "e25_paths.json"
    _need(p)
    J = load_json(p)
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE * 0.8, 2.2), sharey=True)
    for ax, key in zip(axes, ("calm", "stress")):
        for i, (nm, path) in enumerate(J[key].items()):
            ax.plot(np.linspace(0, 1, len(path)), path, "-o", ms=2.5, color=S.HIGHLIGHT if "BRACE" in nm else CAT[1 + i], label=nm)
        ax.set_title(f"{key} episode"); ax.set_xlabel("Time (fraction)")
    axes[0].set_ylabel("Remaining inventory (fraction)"); axes[0].legend(fontsize=5.8)
    S.save(fig, "F25_example_paths")
    return "ok"


def f26():
    p = RESULTS / "e14_scaling.csv"
    _need(p)
    T = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE, 2.2))
    for i, f in enumerate([f for f in FAM_LABEL if f in set(T.family)]):
        d = T[T.family == f]
        axes[0].plot(d.B, d.events_per_sec, "-o", ms=2.5, color=CAT[i % 8], label=FAM_LABEL[f])
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Parallel environments"); axes[0].set_ylabel("Simulated events per second")
    axes[0].legend(fontsize=5.5, ncol=2)
    tt = RESULTS / "metrics" / "e14_train_time.csv"
    if tt.exists():
        G = pd.read_csv(tt).sort_values("gpu_hours")
        axes[1].barh(G.name, G.gpu_hours, color=CAT[0], height=0.6)
        axes[1].set_xlabel("GPU-hours per training run (mean)")
    fig.suptitle("Compute scaling (GTX 1080 Ti)", fontsize=8)
    S.save(fig, "F26_compute")
    return "ok"


ALL = {"F01": f01, "F02": f02, "F03": f03, "F04": f04, "F05": f05, "F06": f06, "F07": f07, "F08": f08, "F09": f09,
       "F10": f10, "F11": f11, "F12": f12, "F13": f13, "F14": f14, "F15": f15, "F16-17": f16_f17, "F18": f18,
       "F19": f19, "F20": f20, "F21": f21, "F22": f22, "F23": f23, "F24": f24, "F25": f25, "F26": f26}


def make_all():
    status = {}
    for k, fn in ALL.items():
        try:
            status[k] = fn()
        except Exception as e:  # noqa: BLE001
            status[k] = f"skipped: {type(e).__name__}: {e}"
            plt.close("all")
    save_json(status, RESULTS / "figures" / "status.json")
    return status
