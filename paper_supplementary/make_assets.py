"""Build every figure, table and in-text number of the paper from the verified result files.

  python make_assets.py [RESULTS_DIR]     (default: /wd/users/s24124/BRACE_v2/review_A13/out)

Writes ../figures/*.pdf, ../generated/numbers.tex (one macro per number used in the text) and ../generated/tab_*.tex.
Nothing in the manuscript's results is typed by hand: re-running this script after a re-analysis updates the paper.
Inputs (JSON written by review_A13/scripts/analyze.py, analyze_a14.py, scenarios.py, theory_check.py):
E1, E2, E3, E4, E5, E6, E7_E8, F1, F3, F3ACC, F3H0, F4, F7_discovery, S7, F6_theory_check.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/wd/users/s24124/BRACE_v2/review_A13/out")
ROOT = Path(__file__).resolve().parents[1]
FIG, GEN = ROOT / "figures", ROOT / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)
J = lambda n: json.load(open(OUT / n))  # noqa: E731

STANDARD = ["ac_cal", "ac_lo", "ac_lo_imb", "ac_budget", "twap", "twap_l1", "vwap", "best_expert", "pov", "cj", "imb",
            "ow", "a9_kl", "a9_amb"]
ADVERSARIAL = {"brace", "brace_lik", "brace_know", "brace_mean", "brace_es", "rambo"}
ROBUST = {"stack_dr", "a3", "a4", "a4_es", "mopo"}
C = {"plain": "#1f5fa8", "snes": "#d9730d", "brace": "#b2182b", "ctrl": "#6a51a3", "ac": "#111111", "acc": "#555555",
     "grey": "#b8b8b8", "twap": "#2b8a3e"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.1})

e1, e2, e3, e4, e5, e6, e7 = (J(f) for f in ("E1_results.json", "E2_results.json", "E3_results.json", "E4_results.json",
                                              "E5_results.json", "E6_results.json", "E7_E8.json"))
f1, f3, f3acc, f3h0, f4, f7, s7, f6 = (J(f) for f in ("F1_results.json", "F3_results.json", "F3ACC_results.json",
                                                      "F3H0_results.json", "F4_results.json", "F7_discovery.json",
                                                      "S7_results.json", "F6_theory_check.json"))
GRID = ["0.01", "0.5", "1", "2", "3", "4", "6", "8", "12", "16", "24", "32"]
N = {}


def num(name, x, nd=2, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    N[name] = s.replace("-", "\\nneg{}")
    return N[name]


def ci(name, pair, nd=2):
    N[name] = f"[{pair[0]:+.{nd}f}, {pair[1]:+.{nd}f}]".replace("-", "\\nneg{}")
    return N[name]


def efficient(points):
    """points: list of (cvar, mean). Non-dominated points sorted by CVaR."""
    pts = sorted(points)
    eff = [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1]) and q != p for q in pts)]
    return np.array(sorted(eff))


# =============================================================================================== numbers
E1 = e1["is_hs"]
S11 = E1["schedules_11set"]
tw = S11["twap@qrr"]
num("twapMean", tw["mean"]); num("twapCvar", tw["cvar"])
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    r = E1[m]
    num(f"{key}Mean", r["mean"]); num(f"{key}Cvar", r["cvar"])
    num(f"{key}VsTwapPct", 100 * (r["cvar"] - tw["cvar"]) / tw["cvar"], 1, True)
    num(f"{key}D", r["F_AC"]["D_point"], 2, True); ci(f"{key}DCI", r["F_AC"]["D_ci95"])
    num(f"{key}DS", r["F_S"]["D_point"], 2, True); ci(f"{key}DSCI", r["F_S"]["D_ci95"])
    num(f"{key}DBps", e1["is_bps"][m]["F_AC"]["D_point"], 2, True); ci(f"{key}DBpsCI", e1["is_bps"][m]["F_AC"]["D_ci95"])
    N[f"{key}SetsAbove"] = str(r["F_AC"]["sets_D_above0"])
for k in ("3", "4"):
    num(f"acK{k}Mean", S11[f"ac:{k}"]["mean"]); num(f"acK{k}Cvar", S11[f"ac:{k}"]["cvar"])
num("accSixMean", S11["acc:6"]["mean"]); num("accSixCvar", S11["acc:6"]["cvar"])
num("acMinCvar", min(S11[f"ac:{k}"]["cvar"] for k in GRID))
E7 = e7["E7a_two_way_is_hs"]
for key, lab in (("plainTw", "stack@qr - twap@qrr"), ("snesTw", "ppo_snes@qr - twap@qrr"), ("plainKl", "stack@qr - a9_kl@qrr"),
                 ("snesKl", "ppo_snes@qr - a9_kl@qrr"), ("braceCtrl", "brace@qrr - stack@qrr")):
    for meas, mm in (("Cvar", "cvar"), ("Mean", "mean")):
        r = E7[f"{lab} | {mm}"]
        num(f"{key}{meas}", r["point"], 2, True); ci(f"{key}{meas}CI", r["ci95"])
rc = e7["E7c_reality_check_is_hs"]
num("rcKlGain", rc["a9_kl@qrr"]["best_gain_hs"], 2, True); num("rcKlP", rc["a9_kl@qrr"]["p_reality_check"], 2)
N["rcKlBetter"] = str(rc["a9_kl@qrr"]["n_variants_better_point"]); N["rcTwBetter"] = str(rc["twap@qrr"]["n_variants_better_point"])
N["rcNVariants"] = str(len(rc["a9_kl@qrr"]["per_variant_gain"]))
rcb = e7["E7c_reality_check_is_bps"]
N["rcKlBetterBps"] = str(rcb["a9_kl@qrr"]["n_variants_better_point"]); num("rcKlPBps", rcb["a9_kl@qrr"]["p_reality_check"], 2)
e8 = e7["E8_sim_replay_agreement_63_methods"]["is_hs"]
sm = [v["mean"]["spearman"] for v in e8.values()]; sc = [v["cvar"]["spearman"] for v in e8.values()]
num("rhoMeanLo", min(sm), 2, True); num("rhoMeanHi", max(sm), 2, True); N["rhoMeanNeg"] = str(sum(x < 0 for x in sm))
num("rhoCvarLo", min(sc), 2); num("rhoCvarHi", max(sc), 2); N["rhoPairs"] = str(len(sm))
# E2 clones and urgency
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr"), ("ctrl", "stack@qrr")):
    a = e2[m]["aggregate"]
    num(f"{key}KT", a["kT_eff_min_mean_max"][1]); num(f"{key}Forced", 100 * a["forced_final_fraction_mean"], 0)
    g = a["cloneG"]["share_of_tail_reduction_vs_twap_reproduced"]
    N[f"{key}CloneShare"] = f"{100 * g[0]:.0f}--{100 * g[2]:.0f}"
    num(f"{key}CloneShareMean", 100 * g[1], 0)
    d = a["cloneG"]["policy_minus_clone_cvar"]
    N[f"{key}CloneCvar"] = f"{d[0]:+.2f} to {d[2]:+.2f}".replace("-", "\\nneg{}")
    dm = a["cloneG"]["policy_minus_clone_mean"]
    N[f"{key}CloneMean"] = f"{dm[0]:+.2f} to {dm[2]:+.2f}".replace("-", "\\nneg{}")
# E3 adversary direction
E3s = e3["simulator"]["cvar"]["per_set"]
shares = [v["rand_share_of_adv_reduction"] for v in E3s.values()]
N["randShareMedian"] = f"{100 * np.median(shares):.0f}"
N["advBelowSets"] = str(sum(v["adv-none"]["below0"] for v in E3s.values()))
N["randDiffSets"] = str(sum(v["rand-none"]["below0"] or v["rand-none"]["above0"] for v in E3s.values()))
R3 = e3["replay"]
for k, lab in (("advNone", "adv-none"), ("randNone", "rand-none"), ("advRand", "adv-rand")):
    num(f"{k}RpCvar", R3["cvar"][lab]["diff"], 2, True); ci(f"{k}RpCvarCI", R3["cvar"][lab]["ci95_two_way"])
    num(f"{k}RpMean", R3["mean"][lab]["diff"], 2, True); ci(f"{k}RpMeanCI", R3["mean"][lab]["ci95_two_way"])
num("advRpCvar", R3["cvar"]["adv"]); num("advRpMean", R3["mean"]["adv"])
# E6 budget
r6 = e6["replay"]
num("budgetMean", r6["mean"]["diff"], 2, True); ci("budgetMeanCI", r6["mean"]["ci95_two_way"])
num("budgetCvar", r6["cvar"]["diff"], 2, True); ci("budgetCvarCI", r6["cvar"]["ci95_two_way"])
# E5 confirmatory (fresh days)
E5 = e5["is_hs"]
num("frTwapMean", E5["twap"]["mean"]); num("frTwapCvar", E5["twap"]["cvar"])
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    r = E5[m]
    num(f"fr{key}Mean", r["mean"]); num(f"fr{key}Cvar", r["cvar"])
    num(f"fr{key}Cone", r["C1_cvar_minus_twap"], 2, True); ci(f"fr{key}ConeCI", r["C1_ci95"])
    num(f"fr{key}Pct", 100 * r["C1_cvar_minus_twap"] / E5["twap"]["cvar"], 0, True)
    num(f"fr{key}Ctwo", r["C2_D_vs_F_AC"], 2, True); ci(f"fr{key}CtwoCI", r["C2_ci95"])
cs = E5["confirmatory_stack"]
N["frConeHolm"] = "<0.001" if cs["C1_p_holm"] < 0.001 else f"{cs['C1_p_holm']:.3f}"
N["frCtwoHolm"] = f"{cs['C2_p_holm']:.2f}"
E5b = e5["is_bps"]
num("frConeBps", E5b["stack@qr"]["C1_cvar_minus_twap"], 2, True); ci("frConeBpsCI", E5b["stack@qr"]["C1_ci95"])
num("frCtwoBps", E5b["stack@qr"]["C2_D_vs_F_AC"], 2, True); ci("frCtwoBpsCI", E5b["stack@qr"]["C2_ci95"])
N["frConeBpsHolm"] = f"{E5b['confirmatory_stack']['C1_p_holm']:.3f}"
N["frNDays"], N["frNEp"] = str(e5["n_days"]), f"{e5['episodes']:,}".replace(",", "{,}")
# F3 adaptivity (confirmatory) and post hoc checks
HA = f3["is_hs"]["H_A"]
num("haCvar", HA["cvar_policy_minus_cloneG"], 2, True); ci("haCvarCI", HA["ci95"])
num("haMean", HA["mean_policy_minus_cloneG"], 2, True); ci("haMeanCI", HA["mean_ci95"])
N["haP"] = "<0.0001" if HA["p_one_sided"] == 0 else f"{HA['p_one_sided']:.4f}"
ps = sorted(HA["per_seed_cvar_diff"].values())
N["haSeeds"] = f"{ps[0]:+.2f} to {ps[-1]:+.2f}".replace("-", "\\nneg{}")
HAb = f3["is_bps"]["H_A"]
num("haCvarBps", HAb["cvar_policy_minus_cloneG"], 2, True); ci("haCvarBpsCI", HAb["ci95"]); N["haPBps"] = f"{HAb['p_one_sided']:.3f}"
N["haDraws"] = str(len(HA["sets"]))
sec = f3["is_hs"]["secondary_rp_fresh"]
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    g = sec[m]["cloneG"]
    num(f"fr{key}CloneCvar", g["cvar_policy_minus_clone"], 2, True); ci(f"fr{key}CloneCvarCI", g["ci95"])
    sh = g["share_of_tail_reduction_vs_twap_reproduced"]
    N[f"fr{key}CloneShare"] = f"{100 * sh['min']:.0f}--{100 * sh['max']:.0f}"
    num(f"fr{key}CloneShareMean", 100 * sh["mean"], 0)
H0 = f3h0["cloneG"]
num("hzCvar", H0["cvar_policy_minus_clone"], 2, True); ci("hzCvarCI", H0["ci95"])
num("hzMean", H0["mean_policy_minus_clone"], 2, True); ci("hzMeanCI", H0["mean_ci95"])
N["hzSeedsUp"] = str(sum(v > 0 for v in H0["per_seed"].values()))
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    r = f3acc[m]["F_acc"]
    num(f"acc{key}D", r["D"], 2, True); ci(f"acc{key}DCI", r["ci95"])
num("accSnesBelowPct", 100 * f3acc["ppo_snes@qr"]["F_acc"]["share_resamples_cvar_below_frontier_min"], 0)
# F1 depth on fresh days, E4 on old sets
for h in ("h0", "h60"):
    r = f1["is_hs"][h]
    num(f"fr{h}TwapCvar", r["twap"]["cvar"])
    for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
        num(f"fr{key}{h}Pct", r[m]["cvar_minus_twap_pct"], 0, True)
        num(f"fr{key}{h}", r[m]["cvar_minus_twap"], 2, True); ci(f"fr{key}{h}CI", r[m]["cvar_minus_twap_ci95"])
        num(f"fr{key}{h}Ov", 100 * r[m]["overflow_share"], 0)
    num(f"frtwap{h}Ov", 100 * r["twap"]["overflow_share"], 0)
for h in ("h0", "h60", "hinf"):
    for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
        num(f"old{key}{h}Pct", e4[h]["methods"][m]["cvar_rel_twap_pct"], 1, True)
ov = e4["h0"]["share_of_market_orders_beyond_visible_book"]
N["oldOvRange"] = f"{100 * min(ov.values()):.0f}--{100 * max(ov.values()):.0f}"
# F4 audit
for col, tag in (("is_hs", ""), ("is_bps", "Bps")):
    s = f4[col]["summary"]["F_AC"]
    N[f"auditLearned{tag}"] = str(s["learned"]); N[f"auditBelow{tag}"] = str(len(s["D_below0_BH"]))
    N[f"auditAbove{tag}"] = str(s["D_above0_BH_learned"]); N[f"auditDominated{tag}"] = str(s["dominated_by_one_point_learned"])
N["auditMethods"] = str(f4["n_methods"])
# F7 scenarios and S7
foc = f7["focus"]
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    ds = [v["D"] for v in foc[m].values()]
    N[f"scen{key}Range"] = f"{min(ds):+.2f} to {max(ds):+.2f}".replace("-", "\\nneg{}")
    num(f"scen{key}TrendLow", foc[m]["trend:low"]["D"], 2, True)
N["scenGroups"] = str(len(f7["ranks"])); N["scenCarried"] = str(len(f7["carried_forward"]))
av = s7["avg"]
for key, m in (("plain", "stack@qr"), ("snes", "ppo_snes@qr"), ("brace", "brace@qrr")):
    num(f"stress{key}D", av[m]["D"], 2, True); ci(f"stress{key}DCI", av[m]["ci95"])
hz = s7["sets"]["e9_horizon"]["methods"]
num("stressHorizonBrace", hz["brace@qrr"]["D"], 2, True); ci("stressHorizonBraceCI", hz["brace@qrr"]["ci95"])
num("stressHorizonTwapLo", hz["twap_l1@qrr"]["D"], 1, True)
num("stressSizeTwapLo", s7["sets"]["e9_size"]["methods"]["twap_l1@qrr"]["D"], 1, True)
# F6 theory
rows = {r["eps"]: r for r in f6["rows"]}
num("epsCvar", f6["eps_cvar95"]); num("kKappa", f6["k95"], 3)
N["thMaxDiff"] = f"{max(r['max_abs_diff_to_MV_schedule'] for r in f6['rows'] if r['max_abs_diff_to_MV_schedule'] == r['max_abs_diff_to_MV_schedule']):.0e}".replace("e-0", "e-")
# order mix on the fresh days (E5 episode files): market and limit orders per episode, seed means
import pandas as pd  # noqa: E402
for key, m, seeds in (("plain", "stack@qr", 10), ("snes", "ppo_snes@qr", 5), ("brace", "brace@qrr", 5)):
    mo, lo, anyl = [], [], []
    for s in range(seeds):
        d = pd.read_parquet(OUT / "E5" / "rp_fresh" / f"run:{m}_s{s}.parquet", columns=["n_mo", "n_lim"])
        mo.append(d.n_mo.mean()); lo.append(d.n_lim.mean()); anyl.append((d.n_lim > 0).mean())
    num(f"mix{key}MO", float(np.mean(mo)), 1); num(f"mix{key}LO", float(np.mean(lo)), 1)
    num(f"mix{key}AnyLO", 100 * float(np.mean(anyl)), 0)

# registered main-study outcomes, parsed from the study's own report (results/v2/RESULTS.md)
REP = Path("/wd/users/s24124/BRACE_v2/full_implementation/results/v2/RESULTS.md").read_text().split("\n")


def rep_row(section, setting, measure):
    on = False
    for line in REP:
        if line.startswith("## "):
            on = line.strip() == f"## {section}"
            continue
        if on and line.startswith("|") and setting in line and (measure is None or f"| {measure}" in line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            return cells
    raise KeyError((section, setting, measure))


def rep_diff(cells):
    d = [c for c in cells if "[" in c][0]
    return d.replace("-", "\\nneg{}")


N["hdrTestMean"] = rep_diff(rep_row("H_DR", "Test (8-12", "mean cost"))
N["heightLaterMean"] = rep_diff(rep_row("H8", "Later test", "mean cost"))
N["heightTestMean"] = rep_diff(rep_row("H8", "Test (8-12", "mean cost"))
N["roneTestMean"] = rep_diff(rep_row("R1", "Test (8-12", "mean cost"))
N["roneLaterMean"] = rep_diff(rep_row("R1", "Later test", "mean cost"))
N["rtwoKnn"] = rep_diff(rep_row("R2: BRACE against PPO on unseen simulators and held-out stocks", "e5_knn", None))
N["rtwoHeld"] = rep_diff(rep_row("R2: BRACE against PPO on unseen simulators and held-out stocks", "held-out stocks", None))

# ---------------------------------------------------------------------------------- write numbers.tex
with open(GEN / "numbers.tex", "w") as fh:
    fh.write("% Generated by supplementary/make_assets.py from the verified result files. Do not edit by hand.\n")
    for k, v in sorted(N.items()):
        if v == "":
            continue
        words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
                 "8": "Eight", "9": "Nine"}
        name = "".join(words.get(ch, ch) for ch in k)
        assert name.isalpha(), k
        fh.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")


# =============================================================================================== tables
def fm(x, nd=2, sign=False):
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", "\\nneg{}")


def fci(p):
    return f"[{fm(p[0], 2, True)}, {fm(p[1], 2, True)}]"


# Table: recorded flow, 11 replay sets
rows_t = [("TWAP", S11["twap@qrr"], None, None),
          (r"AC, $\kappa T=3$", S11["ac:3"], None, None),
          (r"AC, $\kappa T=4$ (KL-robust AC, \texttt{a9\_kl})", S11["a9_kl@qrr"], None, None),
          (r"AC, continuous orders, $\kappa T=6$", S11["acc:6"], None, None)]
lines = []
for lab, v, _, _ in rows_t:
    lines.append(f"{lab} & {fm(v['mean'])} & {fm(v['cvar'])} & {fm(100 * (v['cvar'] - tw['cvar']) / tw['cvar'], 1, True)} & -- \\\\")
lines.append("\\midrule")
for lab, m in ((r"BRACE policy (10 seeds)", "stack@qr"), (r"BRACE + SNES (5)", "ppo_snes@qr"),
               (r"\texttt{brace}, adversarially trained (5)", "brace@qrr")):
    r = E1[m]
    lines.append(f"{lab} & {fm(r['mean'])} & {fm(r['cvar'])} & {fm(100 * (r['cvar'] - tw['cvar']) / tw['cvar'], 1, True)} & "
                 f"{fm(r['F_AC']['D_point'], 2, True)} {fci(r['F_AC']['D_ci95'])} \\\\")
(GEN / "tab_recorded.tex").write_text("\n".join(lines) + "\n")

# Table: fresh days
lines = []
for lab, m in (("BRACE policy", "stack@qr"), ("BRACE + SNES", "ppo_snes@qr"), (r"\texttt{brace}", "brace@qrr")):
    r = E5[m]
    lines.append(f"{lab} & {fm(r['mean'])} & {fm(r['cvar'])} & {fm(r['C1_cvar_minus_twap'], 2, True)} {fci(r['C1_ci95'])} & "
                 f"{fm(r['C2_D_vs_F_AC'], 2, True)} {fci(r['C2_ci95'])} & {fm(f3acc[m]['F_acc']['D'], 2, True)} \\\\")
(GEN / "tab_fresh.tex").write_text("\n".join(lines) + "\n")

# Table: depth sensitivity
lines = []
for lab, m in (("BRACE policy", "stack@qr"), ("BRACE + SNES", "ppo_snes@qr"), (r"\texttt{brace}", "brace@qrr")):
    reg_old = 100 * (E1[m]["cvar"] - tw["cvar"]) / tw["cvar"]
    reg_new = 100 * E5[m]["C1_cvar_minus_twap"] / E5["twap"]["cvar"]
    lines.append(f"{lab} & {fm(reg_old, 1, True)} & {fm(e4['h0']['methods'][m]['cvar_rel_twap_pct'], 1, True)} & "
                 f"{fm(e4['h60']['methods'][m]['cvar_rel_twap_pct'], 1, True)} & {fm(reg_new, 1, True)} & "
                 f"{fm(f1['is_hs']['h0'][m]['cvar_minus_twap_pct'], 1, True)} & {fm(f1['is_hs']['h60'][m]['cvar_minus_twap_pct'], 1, True)} \\\\")
(GEN / "tab_depth.tex").write_text("\n".join(lines) + "\n")

# Table: mechanism
lines = []
for lab, m in (("BRACE policy", "stack@qr"), ("BRACE + SNES", "ppo_snes@qr"), (r"\texttt{brace}", "brace@qrr"),
               (r"\texttt{stack@qrr} (no adversary)", "stack@qrr")):
    a = e2[m]["aggregate"]
    g = a["cloneG"]
    lines.append(f"{lab} & {fm(a['kT_eff_min_mean_max'][1])} & {fm(100 * a['forced_final_fraction_mean'], 0)} & "
                 f"{fm(100 * g['share_of_tail_reduction_vs_twap_reproduced'][1], 0)} "
                 f"({fm(100 * g['share_of_tail_reduction_vs_twap_reproduced'][0], 0)}--{fm(100 * g['share_of_tail_reduction_vs_twap_reproduced'][2], 0)}) & "
                 f"{fm(g['policy_minus_clone_cvar'][1], 2, True)} & {fm(g['policy_minus_clone_mean'][1], 2, True)} \\\\")
(GEN / "tab_mechanism.tex").write_text("\n".join(lines) + "\n")

# Appendix: scenarios (F7) and stress simulators (S7)
lab_feat = {"vol": "volatility", "trend": "price trend", "depth": "bid depth", "imb": "imbalance", "act": "activity",
            "size": "order size", "T": "horizon"}
lines = []
for g in f7["ranks"]:
    feat, lvl = g.split(":")
    lv = {"low": "low", "mid": "middle", "high": "high", "short": "3 min", "long": "6 min"}[lvl]
    if feat == "trend":
        lv = {"low": "falling", "mid": "flat", "high": "rising"}[lvl]
    cells = [f"{lab_feat[feat]}, {lv}"]
    for m in ("stack@qr", "ppo_snes@qr", "brace@qrr"):
        v = f7["focus"][m][g]
        cells.append(f"{fm(v['D'], 2, True)} {fci(v['ci95'])}")
    rk = f7["ranks"][g]["cvar"]
    cells.append(f"{rk['stack@qr']} / {rk['ppo_snes@qr']} / {rk['brace@qrr']}")
    lines.append(" & ".join(cells) + " \\\\")
(GEN / "tab_scenarios.tex").write_text("\n".join(lines) + "\n")
lab_s = {"e9_hivol": "high volatility", "e9_horizon": "12-minute horizon", "e9_size": "0.6\\% orders",
         "e5_knn": "unseen: KNN", "e5_abm": "unseen: agent-based", "e5_gen": "unseen: generative"}
lines = []
for s, lab in lab_s.items():
    r = s7["sets"][s]["methods"]
    cells = [lab] + [f"{fm(r[m]['D'], 2, True)} {fci(r[m]['ci95'])}" for m in ("stack@qr", "ppo_snes@qr", "brace@qrr")]
    best = min((r[m]["D"], m) for m in r if m.split("@")[0] in STANDARD)
    cells.append(f"{fm(best[0], 2, True)} (\\code{{{best[1].split('@')[0].replace('_', chr(92) + '_')}}})")
    cells.append(str(len(s7["sets"][s]["learned_D_below0_BH"])))
    lines.append(" & ".join(cells) + " \\\\")
(GEN / "tab_stress.tex").write_text("\n".join(lines) + "\n")

# =============================================================================================== figures
learned = {m: v for m, v in f4["is_hs"]["methods"].items() if "error" not in v and m.split("@")[0] not in STANDARD}


def frontier_line(ax, pts, **kw):
    e = efficient(pts)
    ax.plot(e[:, 0], e[:, 1], **kw)


# Figure 1: cost-tail planes
fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.3))
ax = axs[0]
for m, v in learned.items():
    if m in ("stack@qr", "ppo_snes@qr", "brace@qrr", "stack@qrr"):
        continue
    ax.scatter(v["cvar"], v["mean"], s=9, color=C["grey"], zorder=1, lw=0)
ax.scatter([], [], s=9, color=C["grey"], label="other learned methods (46)")
acpts = [(S11[f"ac:{k}"]["cvar"], S11[f"ac:{k}"]["mean"]) for k in GRID]
accpts = [(S11[f"acc:{k}"]["cvar"], S11[f"acc:{k}"]["mean"]) for k in GRID]
frontier_line(ax, acpts, color=C["ac"], marker="o", ms=2.5, label="AC frontier (market orders)", zorder=3)
frontier_line(ax, accpts, color=C["acc"], ls="--", marker="s", ms=2, label="AC, continuous orders", zorder=3)
for lab, m, col, mk in (("BRACE policy", "stack@qr", C["plain"], "o"), ("BRACE + SNES", "ppo_snes@qr", C["snes"], "D"),
                        ("brace (adversary)", "brace@qrr", C["brace"], "^"), ("stack@qrr (no adversary)", "stack@qrr", C["ctrl"], "v")):
    v = f4["is_hs"]["methods"][m]
    ax.scatter(v["cvar"], v["mean"], s=30, color=col, marker=mk, label=lab, zorder=5, edgecolor="white", lw=0.5)
ax.scatter(tw["cvar"], tw["mean"], s=30, color=C["twap"], marker="s", label="TWAP", zorder=5, edgecolor="white", lw=0.5)
ax.set_xlim(14.5, 36); ax.set_ylim(2.5, 3.65)
ax.set_xlabel("CVaR95 of implementation shortfall (hs)"); ax.set_ylabel("Mean implementation shortfall (hs)")
ax.set_title("(a) Recorded order flow, 11 replay sets")
handles, labels = ax.get_legend_handles_labels()
ax = axs[1]
S5 = E5["schedules"]
acf = [(S5[f"ac:{k}"]["cvar"], S5[f"ac:{k}"]["mean"]) for k in GRID]
accf = [(v["cvar"], v["mean"]) for v in f3acc["acc"].values()]
frontier_line(ax, acf, color=C["ac"], marker="o", ms=2.5, label="AC frontier (market orders)", zorder=3)
frontier_line(ax, accf, color=C["acc"], ls="--", marker="s", ms=2, label="AC, continuous orders", zorder=3)
for lab, m, col, mk in (("BRACE policy", "stack@qr", C["plain"], "o"), ("BRACE + SNES", "ppo_snes@qr", C["snes"], "D"),
                        ("brace (adversary)", "brace@qrr", C["brace"], "^")):
    v = E5[m]
    ax.scatter(v["cvar"], v["mean"], s=30, color=col, marker=mk, zorder=5, edgecolor="white", lw=0.5)
ax.scatter(E5["twap"]["cvar"], E5["twap"]["mean"], s=30, color=C["twap"], marker="s", zorder=5, edgecolor="white", lw=0.5)
ax.set_xlabel("CVaR95 (hs)"); ax.set_title(f"(b) {e5['n_days']} fresh IEX days (confirmatory set)")
ax.set_xlim(15.5, 25.5)
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(w_pad=1.2, rect=(0, 0.13, 1, 1))
fig.savefig(FIG / "fig1_cost_tail.pdf"); plt.close(fig)

# Figure 2: frontier regret of all learned methods
fig, ax = plt.subplots(figsize=(6.9, 2.3))
items = sorted(learned.items(), key=lambda kv: kv[1]["F_AC"]["D"])
for i, (m, v) in enumerate(items):
    base = m.split("@")[0]
    col = (C["brace"] if base in ADVERSARIAL else C["ctrl"] if base in ROBUST else
           C["plain"] if m == "stack@qr" else C["snes"] if m == "ppo_snes@qr" else "#7a7a7a")
    lo, hi = v["F_AC"]["ci95"]
    ax.plot([i, i], [lo, hi], color=col, lw=0.9, alpha=0.8)
    ax.scatter(i, v["F_AC"]["D"], s=11, color=col, zorder=3, lw=0)
    if m in ("stack@qr", "ppo_snes@qr", "brace@qrr", "stack@qrr", "rambo@qrr", "mopo@qrr"):
        lab = {"stack@qr": "BRACE", "ppo_snes@qr": "BRACE+SNES", "brace@qrr": "brace", "stack@qrr": "stack@qrr",
               "rambo@qrr": "RAMBO-style", "mopo@qrr": "MOPO penalty"}[m]
        ax.annotate(lab, (i, hi), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.2, color=col, rotation=90, va="bottom")
ax.axhline(0, color="black", lw=0.6)
ax.set_xlim(-1, len(items)); ax.set_ylim(-0.3, 1.6)
ax.set_xticks([]); ax.set_xlabel(f"{len(items)} learned methods, sorted by frontier regret")
ax.set_ylabel("Frontier regret $D$ (hs)")
for lab, col in (("adversarial / BRACE-adversary variants", C["brace"]), ("other robust-RL baselines", C["ctrl"]),
                 ("BRACE policy", C["plain"]), ("BRACE + SNES", C["snes"]), ("other learned", "#7a7a7a")):
    ax.scatter([], [], color=col, s=11, label=lab)
ax.legend(loc="upper left", frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout()
fig.savefig(FIG / "fig2_regret.pdf"); plt.close(fig)

# Figure 3: theory and mechanism
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axs[0]
rr = [r for r in f6["rows"] if 0 < r["eps"] < 8]
ax.plot([r["eps"] for r in rr], [r["kappaT"] for r in rr], color=C["ac"], marker="o", ms=3)
ax.axvline(f6["eps_cvar95"], color=C["snes"], ls=":", lw=1)
ax.text(f6["eps_cvar95"] * 1.08, 3, "CVaR$_{0.95}$\nequivalent", fontsize=6.5, color=C["snes"])
ax.set_xscale("log"); ax.set_xlabel(r"adversary's KL budget $\varepsilon$"); ax.set_ylabel(r"robust-optimal urgency $\kappa T$")
ax.set_title("(a) Proposition 1, discrete AC model ($N=10$)")
ax = axs[1]
names = list(E3s)
lab_map = {"v2_test": "test", "v2_oot": "later test", "v2_heldout_test": "held-out, test", "v2_heldout_oot": "held-out, later",
           "e9_hivol": "high vol.", "e9_horizon": "12-min horizon", "e9_size": "0.6% orders"}
y = np.arange(len(names) + 1)
for i, n in enumerate(names):
    for key, col, dy in (("adv-none", C["brace"], -0.15), ("rand-none", C["grey"], 0.15)):
        v = E3s[n][key]
        ax.plot(v["ci95"], [i + dy, i + dy], color=col, lw=1.2)
        ax.scatter(v["diff"], i + dy, color=col, s=12, zorder=3)
i = len(names)
for key, col, dy in (("adv-none", C["brace"], -0.15), ("rand-none", C["grey"], 0.15)):
    v = R3["cvar"][key]
    ax.plot(v["ci95_two_way"], [i + dy, i + dy], color=col, lw=1.2)
    ax.scatter(v["diff"], i + dy, color=col, s=12, zorder=3)
ax.axvline(0, color="black", lw=0.6)
ax.set_yticks(y); ax.set_yticklabels([f"sim: {lab_map[n]}" for n in names] + ["recorded flow (11 sets)"], fontsize=6.5)
ax.invert_yaxis(); ax.set_xlabel("CVaR95 change against the no-adversary twin (hs)")
ax.scatter([], [], color=C["brace"], s=12, label="trained adversary"); ax.scatter([], [], color=C["grey"], s=12, label="random direction, same norm")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, frameon=False)
ax.set_title("(b) Does the adversary's direction matter?")
fig.tight_layout(w_pad=1.0)
fig.savefig(FIG / "fig3_theory_mechanism.pdf"); plt.close(fig)

# Figure 4: depth sensitivity
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.2), sharey=True)
rules = ["registered", "deep book,\n$h=0$", "deep book,\n$h=60$ s"]
for ax, title, vals in (
        (axs[0], "(a) 11 recorded-flow sets", {m: [100 * (E1[m]["cvar"] - tw["cvar"]) / tw["cvar"], e4["h0"]["methods"][m]["cvar_rel_twap_pct"],
                                                   e4["h60"]["methods"][m]["cvar_rel_twap_pct"]] for m in ("stack@qr", "ppo_snes@qr", "brace@qrr")}),
        (axs[1], f"(b) {e5['n_days']} fresh IEX days", {m: [100 * E5[m]["C1_cvar_minus_twap"] / E5["twap"]["cvar"], f1["is_hs"]["h0"][m]["cvar_minus_twap_pct"],
                                                            f1["is_hs"]["h60"][m]["cvar_minus_twap_pct"]] for m in ("stack@qr", "ppo_snes@qr", "brace@qrr")})):
    for j, (m, col, mk, lab) in enumerate((("stack@qr", C["plain"], "o", "BRACE policy"), ("ppo_snes@qr", C["snes"], "D", "BRACE + SNES"),
                                           ("brace@qrr", C["brace"], "^", "brace"))):
        x = np.arange(3) + (j - 1) * 0.18
        ax.plot(x, np.clip(vals[m], -60, 75), color=col, lw=0.8, alpha=0.6)
        ax.scatter(x, np.clip(vals[m], -60, 75), color=col, marker=mk, s=20, label=lab, zorder=3)
        for xi, v in zip(x, vals[m]):
            if v > 75:
                ax.annotate(f"{v:+.0f}%", (xi, 75), xytext=(2, -2), textcoords="offset points", fontsize=6, color=col)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(rules); ax.set_title(title)
axs[0].set_ylabel("CVaR95 relative to TWAP (%)"); axs[0].legend(loc="upper left", frameon=False)
fig.tight_layout(w_pad=1.0)
fig.savefig(FIG / "fig4_depth.pdf"); plt.close(fig)
print(f"{len(N)} numbers, 4 tables, 4 figures written to {ROOT}")
