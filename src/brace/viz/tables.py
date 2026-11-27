"""Tables T1-T17 (PDF Section 6.2) as CSV + LaTeX (booktabs), filled only from stored results.
Best (bold) and second-best (underlined) are marked for minimisation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from brace.exp.analysis import M, nice
from brace.utils.common import CONFIGS, DATA_PROC, RESULTS, ROOT, load_json, save_json

OUT = [RESULTS / "tables", ROOT / "paper" / "tables"]


def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}" if abs(v) >= 10 ** -nd or v == 0 else f"{v:.1e}"
    return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write(df: pd.DataFrame, name: str, caption: str, minimise: list | None = None, nd=2, note: str = ""):
    for d in OUT:
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / f"{name}.csv", index=False)
    cols = list(df.columns)
    marks = {}
    for c in minimise or []:
        if c in df and pd.api.types.is_numeric_dtype(df[c]):
            order = df[c].rank(method="min")
            marks[c] = order
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
             r"\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(_fmt(c) for c in cols) + r" \\", r"\midrule"]
    for i, r in df.iterrows():
        cells = []
        for c in cols:
            s = _fmt(r[c], nd)
            if c in marks and np.isfinite(r[c]) if isinstance(r[c], (float, np.floating)) else False:
                if marks[c].loc[i] == 1:
                    s = rf"\textbf{{{s}}}"
                elif marks[c].loc[i] == 2:
                    s = rf"\underline{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    for d in OUT:
        (d / f"{name}.tex").write_text("\n".join(lines))
    return df


def t01():
    rows = [
        ("Espana et al. (2025)", "QR", "DDQN", "none", "none", "no", "no", "no"),
        ("Bodor & Carlier (2025), MDQR", "neural QR", "--", "--", "--", "--", "--", "no"),
        ("Cheridito & Weiss (2025)", "agent-based", "log-normal AC", "none", "none", "no", "yes", "no"),
        ("Rigter et al. (2022), RAMBO", "learned model", "offline RL", "none", "adversarial model", "--", "--", "no"),
        ("Uehara & Sun (2022), CPPO", "model class", "pessimistic", "none", "constrained set", "--", "--", "no"),
        ("Yao et al. (2023), CCPO", "--", "threshold-cond.", "expected cost", "--", "--", "--", "no"),
        ("Spooner & Savani (2020)", "Avellaneda-Stoikov", "adversarial RL", "risk-averse", "unconstrained adv.", "no", "yes", "no"),
        ("Coletta et al. (2023)", "cond. GAN", "--", "--", "feature attacks", "no", "--", "partial"),
        ("BRACE revised (this work)", "QR + bounded residual", "residual over prior", "CVaR (kappa-cond.)",
         "likelihood + knowledge-constrained adversary", "yes", "yes", "yes (validated, E6)")]
    df = pd.DataFrame(rows, columns=["Work", "Simulator", "Policy", "Risk", "Robustness", "Cross-asset", "Limit orders",
                                     "Exploitation test"])
    return write(df, "T01_literature", "Position against prior art (from the review, Section 2).")


def t02():
    rows = []
    for tk in ["INTC", "MSFT", "AAPL", "AMZN", "GOOG", "SOLUSD"]:
        p = DATA_PROC / f"meta_{tk}.json"
        if not p.exists():
            continue
        j = load_json(p)
        m, s = j["meta"], j["stats"]
        role = {"INTC": "train", "AAPL": "train", "GOOG": "train", "MSFT": "held-out", "AMZN": "held-out"}.get(tk, "shift test")
        rows.append({"Asset": tk, "Tick regime": "large" if m["large_tick"] else "small", "Price ($)": m["price"],
                     "Median spread (ticks)": m["median_spread_ticks"], "Coarse tick w": m["w"], "AES": m["aes"],
                     "QR events/s": m["events_per_sec"], "Daily vol. (shares)": m["daily_volume"],
                     "sigma_D (%)": 100 * m["sigma_d"], "Role": role})
    return write(pd.DataFrame(rows), "T02_datasets", "Dataset characteristics (LOBSTER 2012-06-21 sample day; Tardis Coinbase SOL-USD 2024-03-01).")


def t03():
    rows = [("A1 calibrated control", "L", "H", "L", "M", "H", "L"), ("A2 Bayes-adaptive", "M", "M", "M", "M", "H", "L"),
            ("A3 posterior ensemble", "M", "M", "H", "H", "H", "L-M"), ("A4 family ensemble", "M-H", "M", "H", "H", "M", "L-M"),
            ("A5 pessimistic MBRL", "M", "M", "M", "M", "L", "M"), ("A6 generative + RL", "H", "L", "L", "M", "L", "H"),
            ("A11 parametric search", "inherits", "inherits", "M", "H", "H", "L"), ("A12 standard deep RL", "inherits", "inherits", "L", "M", "L", "H"),
            ("BRACE revised", "H", "M (bound + knowledge)", "M-H", "H", "M", "M")]
    df = pd.DataFrame(rows, columns=["Approach", "On-manifold", "Off-manifold", "Robust", "Tail risk", "Interpretable", "Exploitation risk"])
    return write(df, "T03_methods", "Condensed methodological comparison (prior judgements of Section 3.4; measured cells are in T7-T13).")


def t04():
    cal = load_json(RESULTS / "calibration" / "calibration_report.json")
    rows = []
    for tk, v in cal.get("theta_fit", {}).items():
        rows.append({"Asset": tk, "theta": v["theta"], "theta_direct": v["theta_direct"], "theta_reinit": v["theta_reinit"],
                     "c_stab": v["c_stab"], "sim RV (w^2/s)": v["sim"]["rv_w2"], "target RV": v["target_rv_w2"],
                     "sim mean best": v["sim"]["mean_best"], "target mean best": v["target_mean_best"],
                     "eps (nats/event)": cal.get("epsilon", {}).get(tk, np.nan),
                     "QR-R val LL": cal.get("base_val_ll", {}).get(tk, np.nan)})
    df = pd.DataFrame(rows)
    note = (f"Residual: GRU hidden 32, bound b=1; eps = 95th percentile of the validation LL drop over "
            f"{len(next(iter(cal.get('epsilon_drops', {'x': [0]}).values())))} block-bootstrap refits.")
    return write(df, "T04_calibration", "Simulator calibration and constraint set.", nd=3, note=note)


def t05_t06(cfg):
    rows = [("E0", "QR (train params)", "3", "2048", "25 it x 1024 eps", "--"),
            ("E1", "8 families x 5 assets", "--", "128 x 300 s", "--", "validation LL"),
            ("E2", "8 families", "--", "1000 (TWAP, POV)", "--", "--"),
            ("E3", "QR-R adversarial", "1", "2048", "12 adversary updates", "eps grid x variant"),
            ("E4", "test-period QR-R", "3 (sched.: 1)", "2048 (CRN)", "25 it x 1024 eps", "equal trials"),
            ("E5", "8 test families", "3", "2048 per cell", "25 it x 1024 eps", "equal"),
            ("E6", "4 artifacts + clean", "2", "2048", "25 it", "thresholds on 2 artifacts"),
            ("E7", "Markov-modulated QR-Hawkes", "3", "2048", "25 it", "--"),
            ("E8", "test-period QR-R, 10 kappa", "2-3", "2048 per kappa", "25 it", "--"),
            ("E9", "5 held-out axes", "3", "2048", "--", "none on held-out data"),
            ("E10-E11", "QR-R", "2-3", "2048", "25 it", "--"),
            ("E12", "validation-period QR-R", "1", "2048", "25 it", "OAT + Sobol"),
            ("E13", "test-period QR-R + perturbations", "3", "2048", "10 post-hoc adversary updates", "--")]
    write(pd.DataFrame(rows, columns=["Exp.", "Environments", "Seeds", "Eval. episodes", "Step budget", "Tuning"]),
          "T05_configs", "Experimental configurations (scaled; PDF budgets in AUDIT.md).")
    p, a, ad = cfg["policy"], cfg["policy"]["ppo"], cfg["adversary"]
    rows = [("PPO", "lr", a["lr"]), ("PPO", "clip", a["clip"]), ("PPO", "epochs x minibatches", f"{a['epochs']} x {a['minibatches']}"),
            ("PPO", "GAE lambda / gamma", f"{a['gae_lambda']} / {a['gamma']}"), ("PPO", "entropy (start)", a["ent_coef"]),
            ("Policy", "hidden", p["hidden"]), ("Policy", "b_pi", p["b_pi"]), ("Policy", "envs / iterations", f"{p['n_envs']} / {p['iterations']}"),
            ("Dual", "kp, ki", f"{p['dual']['kp']}, {p['dual']['ki']}"), ("Dual", "kappa bins", p["dual"]["n_kappa_bins"]),
            ("Adversary", "K_adv, lr", f"{ad['every']}, {ad['lr']}"), ("Adversary", "mu_l, mu_I, mu_RT", f"{ad['mu_l']}, {ad['mu_I']}, {ad['mu_rt']}"),
            ("Residual", "hidden, b", f"{cfg['residual']['hidden']}, {cfg['residual']['b']}"),
            ("A11", "CMA-ES popsize x generations", "12 x 25"), ("DDQN", "iterations x updates", "25 x 200")]
    return write(pd.DataFrame(rows, columns=["Component", "Hyperparameter", "Value"]), "T06_hyperparameters",
                 "Hyperparameters (identical step budgets for all learned methods).")


def t07():
    ll = pd.read_csv(RESULTS / "e01" / "heldout_ll.csv")
    D = pd.read_csv(RESULTS / "e01" / "stylised_distances.csv")
    f = load_json(RESULTS / "e02" / "power_law_fits.json") if (RESULTS / "e02" / "power_law_fits.json").exists() else []
    rt = pd.read_csv(RESULTS / "e02" / "roundtrip.csv") if (RESULTS / "e02" / "roundtrip.csv").exists() else None
    fits = pd.DataFrame(f)
    rows = []
    for fam in ["qr", "hawkes", "sdhawkes", "mdqr", "qrr", "gen", "knn", "abm"]:
        r = {"Simulator": fam}
        l = ll[ll.family == fam]
        r["LL/event"] = l.ll_per_event.mean() if len(l) else np.nan
        d = D[D.family == fam]
        r["W1 mean"] = d[["log_dt", "depth_best", "imbalance", "returns_1m", "size"]].mean(1).mean()
        r["mix L1"] = d.type_l1.mean()
        r["disc. AUC"] = d.disc_auc.mean()
        ff = fits[(fits.family == fam) & (fits.kind == "twap")] if len(fits) else []
        r["delta"] = ff.delta.iloc[0] if len(ff) else np.nan
        r["Y"] = ff.Y.iloc[0] if len(ff) else np.nan
        r["RT (ticks)"] = rt[rt.family == fam].rt_mean_ticks.iloc[0] if rt is not None and len(rt[rt.family == fam]) else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df["LL/event_neg"] = -df["LL/event"]
    df = df.drop(columns="LL/event_neg")
    return write(df, "T07_fidelity", "Simulator fidelity (E1, E2): held-out log-likelihood per event (higher is better), "
                 "stylised-fact distances and discriminator AUC (lower is better; 0.5 = indistinguishable), impact exponent.",
                 minimise=["W1 mean", "mix L1", "disc. AUC"], nd=3)


def t08():
    T = pd.read_csv(M / "e04_main.csv")
    df = pd.DataFrame({"Method": T.name, "Mean IS (bps)": T.mean_bps, "Std IS (bps)": T.std_bps,
                       "CVaR_0.95 (bps)": T.cvar95_bps, "CVaR_0.90 (bps)": T.cvar90_bps, "Mean IS (hs)": T.mean_hs,
                       "CVaR_0.95 (hs)": T.cvar95_hs, "Completion (%)": T.completion,
                       "Violation (%)": 100 * T.violation, "Seeds": T.n_seeds})
    return write(df, "T08_main_results", "Main execution results on the test-period nominal QR-R (E4; training assets; "
                 "seed means; kappa_ref; lower is better). Bold = best, underline = second.",
                 minimise=["Mean IS (bps)", "CVaR_0.95 (bps)", "CVaR_0.90 (bps)"])


def t09():
    C = pd.read_csv(M / "e05_matrix.csv")
    P = C.pivot(index="group", columns="test_family", values="regret").reset_index()
    P.insert(0, "Method", [nice(g + "_s0") for g in P.group])
    P = P.drop(columns="group")
    return write(P, "T09_regret_matrix", "Full transfer-regret matrix (hs; mean over seeds). CIs and BH-adjusted p-values: e05_cell_tests.csv.")


def t10():
    T = pd.read_csv(M / "e11_ablations.csv")
    keep = ["id", "change", "d_mean_hs", "d_mean_hs_lo", "d_mean_hs_hi", "p_mean_hs_holm", "d_cvar95_hs",
            "d_heldout_regret_hs", "p_heldout_regret_hs_holm", "component_justified"]
    keep = [k for k in keep if k in T]
    return write(T[keep], "T10_ablations", "Ablations (differences vs the reference; positive = worse; Holm-adjusted p).", nd=3)


def t11():
    rows = []
    E4 = pd.read_csv(M / "e04_main.csv")
    for _, r in E4.iterrows():
        if pd.notna(r.get("welch_p")):
            rows.append({"Experiment": "E4", "Comparison": f"{r['name']} vs BRACE revised", "Test": "Welch (seeds)",
                         "Delta (hs)": r.diff_vs_ref_hs, "p": r.welch_p, "p (Holm)": r.get("welch_p_holm"),
                         "Hedges g": r.hedges_g, "Cliff delta": r.cliffs_delta, "Material": r.material})
    if (M / "e05_summary.csv").exists():
        S = pd.read_csv(M / "e05_summary.csv")
        for _, r in S.iterrows():
            if pd.notna(r.get("wilcoxon_p_vs_ref")):
                rows.append({"Experiment": "E5", "Comparison": f"{r['name']} vs BRACE revised (held-out regret)",
                             "Test": "Wilcoxon (seed x family)", "Delta (hs)": r.heldout_regret, "p": r.wilcoxon_p_vs_ref,
                             "p (Holm)": r.get("p_holm")})
    return write(pd.DataFrame(rows), "T11_statistical_tests", "Statistical tests (seed is the unit of analysis).", nd=3)


def t12():
    rows = []
    if (M / "e09_generalisation.csv").exists():
        G = pd.read_csv(M / "e09_generalisation.csv")
        for _, r in G.iterrows():
            rows.append({"Axis / perturbation": f"E9 {r.axis}", "Method": r["name"], "Regret / Delta (hs)": r.regret,
                         "CI low": r.ci_lo, "CI high": r.ci_hi})
    if (M / "e13_robustness.csv").exists():
        R = pd.read_csv(M / "e13_robustness.csv")
        for (p, g), d in R.groupby(["perturbation", "group"]):
            if p == "base":
                continue
            rows.append({"Axis / perturbation": f"E13 {p}", "Method": nice(g + "_s0"), "Regret / Delta (hs)": d.d_mean_hs.mean(),
                         "CI low": d.d_mean_hs.min(), "CI high": d.d_mean_hs.max()})
    return write(pd.DataFrame(rows), "T12_robustness_generalisation", "Generalisation regret (E9) and degradation under perturbations (E13; range over seeds).", nd=3)


def t13():
    A = pd.read_csv(M / "e06_auroc.csv")
    return write(A, "T13_exploitation_detection", "Exploitation detection (E6): AUROC with DeLong 95% CI; threshold tuned on "
                 "instant-refill and stale-price artifacts, sensitivity/specificity on held-out artifact types.", nd=3)


def t14():
    T = pd.read_csv(RESULTS / "e14_scaling.csv")
    df = T[T.B == 1024][["family", "events_per_sec", "ms_per_step", "peak_mem_mb"]]
    if (M / "e14_train_time.csv").exists():
        G = pd.read_csv(M / "e14_train_time.csv")
        write(G, "T14b_training_time", "Training time per method (measured run records).")
    return write(df, "T14_compute", "Computational cost per simulator family (B = 1024 parallel books, GTX 1080 Ti).", nd=1)


def t15(rows: list):
    return write(pd.DataFrame(rows, columns=["Observed failure / limitation", "Likely cause", "Evidence", "Mitigation", "Residual risk"]),
                 "T15_limitations", "Limitations and failure analysis.")


def t16():
    T = pd.read_csv(M / "e07_summary.csv")
    return write(T, "T16_belief", "Belief and regime results (E7; mean and sd over seeds).", nd=3)


def t17():
    rows = [("i, d_i", "asset and descriptors (tick/price, spread, AES, V_D, sigma_D)"), ("x_t", "queue sizes (AES units) of K=3 levels per side"),
            ("p_ref", "reference price on the coarse grid (k + 1/2) w"), ("e_n = (t_n, j_n, v_n)", "event time, type (14), size"),
            ("Q, T, N", "parent order (AES units), horizon, decision epochs (10)"), ("a_k = (u_k, delta_k)", "participation x TWAP slice; MO or limit level 1-3"),
            ("hs", "half-spread unit = IS / (tick_bps / 2)"), ("kappa, alpha", "risk budget (hs); CVaR level 0.95 (0.90 secondary)"),
            ("g, b", "residual log-intensity and its bound"), ("Phi", "adversary parameters (linear in psi(x, h))"),
            ("eps", "likelihood slack from block bootstrap"), ("lambda(kappa), nu(kappa)", "Lagrange multiplier and VaR auxiliary")]
    return write(pd.DataFrame(rows, columns=["Symbol", "Meaning"]), "T17_notation", "Notation.")


def make_all(cfg, limitations=None):
    status = {}
    for k, fn in (("T01", t01), ("T02", t02), ("T03", t03), ("T04", t04), ("T05-06", lambda: t05_t06(cfg)), ("T07", t07),
                  ("T08", t08), ("T09", t09), ("T10", t10), ("T11", t11), ("T12", t12), ("T13", t13), ("T14", t14),
                  ("T16", t16), ("T17", t17)):
        try:
            fn()
            status[k] = "ok"
        except Exception as e:  # noqa: BLE001
            status[k] = f"skipped: {type(e).__name__}: {e}"
    if limitations:
        t15(limitations)
        status["T15"] = "ok"
    save_json(status, RESULTS / "tables" / "status.json")
    return status
