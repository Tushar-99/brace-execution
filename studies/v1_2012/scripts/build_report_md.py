"""Generate results/REPORT_numbers.md and results/claims_evidence.csv from stored metrics.
Every number is read from results/ (never typed by hand); hypotheses are judged against
configs/prereg.yaml. The narrative REPORT.md quotes these generated sections."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
R = ROOT / "results"
M = R / "metrics"
PRE = yaml.safe_load(open(ROOT / "configs" / "prereg.yaml"))


def j(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def c(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() else None


def f(x, nd=2):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def main():
    out, claims = [], []
    # ---------------------------------------------------------------- E0
    e0 = j(R / "e00" / "ddqn_reproduction.json")
    rec = j(R / "e00" / "qr_calibration.json")
    if rec:
        rel = {k: v["median_rel_err"] for k, v in rec["recovery"].items()}
        out.append("### E0 Reproduction and infrastructure\n")
        out.append("QR recovery test (median relative error, simulated vs calibrated intensities at the best level): " +
                   "; ".join(f"{k}: " + ", ".join(f"{t} {f(v, 3)}" for t, v in r.items()) for k, r in rel.items()) + "\n")
    if e0:
        out.append(f"DDQN-in-QR vs TWAP in QR (Espana et al.): gain {f(e0['gain_mean'])} hs, seed-level 95% CI "
                   f"[{f(e0['gain_ci'][0])}, {f(e0['gain_ci'][1])}]; reproduced (CI > 0): **{e0['reproduced']}**.\n")
    # ---------------------------------------------------------------- E1 / E2
    ll = c(R / "e01" / "heldout_ll.csv")
    tests = c(R / "e01" / "ll_tests.csv")
    if ll is not None:
        piv = ll.pivot(index="family", columns="asset", values="ll_per_event")
        out.append("### E1 On-manifold fidelity\n")
        out.append("Held-out (test split) log-likelihood per event (nats; higher is better):\n\n" + piv.round(3).to_markdown() + "\n")
        g = tests.groupby("contrast")[["mean", "ci_lo", "ci_hi"]].mean()
        out.append("Paired 5-minute-block bootstrap of QR-R minus reference (mean over assets):\n\n" + g.round(3).to_markdown() + "\n")
        q = tests[tests.contrast == "qrr-qr"]
        md = tests[tests.contrast == "qrr-mdqr"]
        h1a = bool((q.ci_lo > 0).all() and (md["mean"] > -PRE["H1a"]["ll_gap_to_mdqr_tolerance"]).all())
        claims.append({"claim": "H1a QR-R fits held-out flow better than QR and within tolerance of MDQR", "experiment": "E1",
                       "metric": "held-out LL/event", "evidence": f"QR-R minus QR = {f(q['mean'].mean())} (all CI>0: {bool((q.ci_lo > 0).all())}); "
                       f"QR-R minus MDQR = {f(md['mean'].mean())} (tolerance -{PRE['H1a']['ll_gap_to_mdqr_tolerance']})",
                       "status": "supported" if h1a else "not supported", "figure_table": "F6, T7"})
    d = c(R / "e01" / "stylised_distances.csv")
    if d is not None:
        cols = ["log_dt", "depth_best", "imbalance", "returns_1m", "size", "type_l1", "disc_auc", "events_per_sec"]
        out.append("Stylised-fact distances (mean over 5 assets; W1 on standardised values, lower is better) and "
                   "discriminator AUC (0.5 = indistinguishable):\n\n" + d.groupby("family")[cols].mean().round(3).to_markdown() + "\n")
        rr = j(R / "e01" / "meta.json")
        if rr:
            out.append("Real test-period event rates (events/s): " + ", ".join(f"{k} {f(v, 1)}" for k, v in rr["real_event_rates"].items()) + "\n")
    fits = j(R / "e02" / "power_law_fits.json")
    rt = c(R / "e02" / "roundtrip.csv")
    if fits:
        F = pd.DataFrame(fits)
        out.append("### E2 Agent-induced impact\n")
        out.append(F[["family", "kind", "delta", "Y", "delta_ci", "H1b_delta_overlap"]].to_markdown(index=False) + "\n")
        if rt is not None:
            out.append("Round trip (sell then buy back, coarse ticks per unit; >= 0 required):\n\n" + rt.round(3).to_markdown(index=False) + "\n")
        q = F[(F.family == "qrr") & (F.kind == "twap")]
        ok = bool(len(q) and q.H1b_delta_overlap.iloc[0] and rt is not None and rt[rt.family == "qrr"].rt_mean_ticks.iloc[0] >= 0)
        claims.append({"claim": "H1b QR-R meta-order impact inside the published band", "experiment": "E2", "metric": "delta, Y, RT",
                       "evidence": f"QR-R delta = {f(q.delta.iloc[0]) if len(q) else 'n/a'}, CI {q.delta_ci.iloc[0] if len(q) else 'n/a'}",
                       "status": "supported" if ok else "not supported", "figure_table": "F7, F8, T7"})
    # ---------------------------------------------------------------- E3
    e3 = [j(p) for p in sorted((R / "e03").glob("*.json"))]
    if e3:
        T = pd.DataFrame([{k: x[k] for k in ("tag", "variant", "eps_mult", "b", "harm_mean_hs", "harm_ci", "ll_drop_train_assets",
                                             "eps_train_assets", "within_eps", "stylised_rel_increase", "roundtrip_ticks")} |
                          {"n_in_band": sum(x["impact_in_band"]), "impact_means": [round(v, 3) for v in x["impact_means"]]} for x in e3])
        out.append("### E3 Adversary calibration and plausibility (against the frozen behaviour prior)\n")
        out.append(T.round(3).to_markdown(index=False) + "\n")
        thr = 0.10
        ok = T[(T.harm_mean_hs > thr) & (T.ll_drop_train_assets <= T.eps_train_assets) & (T.n_in_band >= 3) &
               (T.stylised_rel_increase <= PRE["E3"]["stylised_distance_rel_tolerance"])]
        out.append(f"Configurations that are **hostile yet consistent** (harm > {thr} hs, LL drop <= eps, >= 3 of 4 probe impacts "
                   f"inside the band, stylised distance increase <= 10%): {list(ok.tag) if len(ok) else 'none'}.\n")
        claims.append({"claim": "C1 constrained adversary is harmful yet plausible (go/no-go gate)", "experiment": "E3",
                       "metric": "harm vs LL drop, impact band, stylised distances",
                       "evidence": f"{len(ok)} of {len(T)} configurations pass all plausibility checks with harm > threshold",
                       "status": "supported" if len(ok) else "not supported (gate: ensemble becomes the main method)", "figure_table": "F9"})
    # ---------------------------------------------------------------- E4
    e4 = c(M / "e04_main.csv")
    if e4 is not None:
        cols = ["name", "n_seeds", "mean_bps", "cvar95_bps", "mean_hs", "mean_hs_ci_lo", "mean_hs_ci_hi", "cvar95_hs", "completion",
                "violation", "diff_vs_ref_hs", "welch_p_holm", "cliffs_delta", "material"]
        out.append("### E4 In-distribution execution (test-period nominal QR-R; seed means)\n")
        out.append(e4[[x for x in cols if x in e4]].round(3).to_markdown(index=False) + "\n")
    # ---------------------------------------------------------------- E5
    e5 = c(M / "e05_summary.csv")
    h2 = j(M / "e05_H2.json")
    if e5 is not None:
        out.append("### E5 Transfer regret (held-out families: KNN, agent-based, generative)\n")
        out.append(e5.round(3).to_markdown(index=False) + "\n")
        out.append(f"H2 decision: `{json.dumps(h2)}`\n")
        claims.append({"claim": "C3/H2 constrained-adversary training lowers held-out transfer regret at bounded nominal cost",
                       "experiment": "E5 (+E4)", "metric": "held-out mean regret; TOST on nominal cost",
                       "evidence": f"rank of BRACE revised: {int((e5.group == 'brace@qrr').values.argmax()) + 1 if (e5.group == 'brace@qrr').any() else 'n/a'} of {len(e5)}; {h2}",
                       "status": "supported" if h2 and h2.get("pass") else "not supported", "figure_table": "F10, F11, T9"})
    # ---------------------------------------------------------------- E6
    a6, h7 = c(M / "e06_auroc.csv"), j(M / "e06_H7.json")
    if a6 is not None:
        out.append("### E6 Exploitation detection\n" + a6.round(3).to_markdown(index=False) + f"\n\nH7: `{json.dumps(h7)}`\n")
        claims.append({"claim": "C2/H7 the protocol detects simulator exploitation (AUROC >= 0.80 on held-out artifacts)",
                       "experiment": "E6", "metric": "AUROC (DeLong CI)", "evidence": json.dumps(h7),
                       "status": "supported" if h7 and h7.get("pass") else "not supported", "figure_table": "F12, F13, T13"})
    # ---------------------------------------------------------------- E7
    e7, h4 = c(M / "e07_summary.csv"), j(M / "e07_H4.json")
    if e7 is not None:
        out.append("### E7 Latent regimes and belief\n" + e7.round(3).to_markdown(index=False) + f"\n\nH4: `{json.dumps(h4)}`\n")
        claims.append({"claim": "H4 switching belief beats memory-only policy after switches and tracks the exact filter",
                       "experiment": "E7", "metric": "post-switch cost; belief log-score", "evidence": json.dumps(h4),
                       "status": "supported" if h4 and h4.get("pass") else "not supported", "figure_table": "F16, F17, T16"})
    # ---------------------------------------------------------------- E8
    h5 = j(M / "e08_H5.json")
    if h5:
        out.append(f"### E8 Risk constraint and frontier\n`{json.dumps(h5)[:1500]}`\n")
        claims.append({"claim": "H5 one kappa-conditioned policy satisfies CVaR <= kappa on >= 90% of the grid", "experiment": "E8",
                       "metric": "upper 95% CVaR bound per kappa; hypervolume", "evidence": f"grid fraction {h5.get('brace', {}).get('grid_fraction_mean')}",
                       "status": "supported" if h5.get("H5_pass") else "not supported", "figure_table": "F14, F15"})
    # ---------------------------------------------------------------- E9 / E10 / E11 / E12 / E13
    e9, h6 = c(M / "e09_generalisation.csv"), j(M / "e09_H6.json")
    if e9 is not None:
        out.append("### E9 Generalisation (regret to the best evaluated candidate on each axis, hs)\n" + e9.round(3).to_markdown(index=False) +
                   f"\n\nH6: `{json.dumps(h6)}`\n")
        claims.append({"claim": "H6 regret below threshold on every held-out axis", "experiment": "E9", "metric": "regret (hs)",
                       "evidence": json.dumps(h6), "status": "supported" if h6 and h6.get("pass") else "not supported", "figure_table": "F22, T12"})
    e10 = c(M / "e10_summary.csv")
    if e10 is not None:
        out.append("### E10 Behaviour prior and residual\n" + e10.round(3).to_markdown(index=False) + "\n")
        r = e10[e10.variant == "residual b=2"]
        ok = bool(len(r) and r.p_improve_vs_scratch.iloc[0] > 0.5 and r.noninf_p_vs_best_expert.iloc[0] < 0.05) if len(r) and "p_improve_vs_scratch" in r else False
        claims.append({"claim": "H3 residual over the prior is more sample-efficient and non-inferior to the best expert", "experiment": "E10",
                       "metric": "iterations to target (IQM); non-inferiority", "evidence": r.to_dict("records")[0] if len(r) else "n/a",
                       "status": "supported" if ok else "not supported", "figure_table": "F18"})
    e11 = c(M / "e11_ablations.csv")
    if e11 is not None:
        cols = [x for x in ("id", "change", "d_mean_hs", "d_mean_hs_lo", "d_mean_hs_hi", "p_mean_hs_holm", "d_cvar95_hs",
                            "d_heldout_regret_hs", "component_justified") if x in e11]
        out.append("### E11 Ablations (positive = removing/replacing the component is worse)\n" + e11[cols].round(3).to_markdown(index=False) + "\n")
    for nm, title in (("e12_oat.csv", "E12 One-at-a-time sensitivity (validation sims)"), ("e12_sobol.csv", "E12 Sobol indices"),
                      ("e13_posthoc.csv", "E13 Post-hoc adversary exploitability"), ("e15_replay.csv", "E15 Real-data replay (direct impact only; biased)"),
                      ("e14_train_time.csv", "E14 Training time")):
        t = c(M / nm)
        if t is not None:
            out.append(f"### {title}\n" + t.round(3).to_markdown(index=False) + "\n")
    e13 = c(M / "e13_robustness.csv")
    if e13 is not None:
        g = e13.groupby(["perturbation", "group"])[["mean_hs", "d_mean_hs"]].mean().reset_index()
        out.append("### E13 Robustness (mean over seeds)\n" + g.round(3).to_markdown(index=False) + "\n")
    (R / "REPORT_numbers.md").write_text("\n".join(out))
    pd.DataFrame(claims).to_csv(R / "claims_evidence.csv", index=False)
    print(f"wrote {len(out)} sections, {len(claims)} claims")


if __name__ == "__main__":
    main()
