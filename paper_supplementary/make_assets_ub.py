"""Benchmark assets (brace_v3 plans PLAN_V5_nasdaq.md, PLAN_V6_benchmark.md and its amendments): numbers, tables and the
leaderboard figure for the benchmark section. Same conventions as make_assets_v3.py: every number in the text is a macro.

  python make_assets_ub.py [V3_OUT] [UB_RESULTS]   (defaults /wd/users/s24124/brace_v3/out, V3_OUT/UB_results.json)

Reads V5_results.json (Nasdaq, tests N1-N3), V4B/V4C_results.json (test outcomes of R1-R3, S1-S3) and UB_results.json
(ub_score.py: every task, every method). Writes ../generated/numbers_ub.tex, tab_ub_tasks.tex, tab_ub_tests.tex (overlay and tests), tab_ub_stress.tex, tab_ub_clones.tex,
tab_ub_board.tex and ../figures/fig_ub_board.pdf. Levels side by side; D is the paper's frontier regret (Definition 1).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/wd/users/s24124/brace_v3/out")
UBF = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "UB_results.json"
ROOT = Path(__file__).resolve().parents[1]
FIG, GEN = ROOT / "figures", ROOT / "generated"
N = {}
WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
         "8": "Eight", "9": "Nine"}


def J(name):
    return json.loads((OUT / name).read_text())


def fm(x, nd=2):
    if round(x, nd) == 0:
        x = 0.0
    return f"{x:.{nd}f}".replace("-", "\\nneg{}")


def fp(p):
    if p < 0.0001:
        return "$<$\\,0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def ci(lo, hi, nd=2):
    return f"[{fm(lo, nd)}, {fm(hi, nd)}]"


def kt_name(k):
    """ac:2 -> 'AC $\\kappa T=2$', acc:2 -> '... cont.', TWAP."""
    if k in ("twap@qrr", "run:twap@qrr_s0", "TWAP"):
        return "TWAP"
    kind, kt = k.split(":")
    return f"AC $\\kappa T={kt}$" + (", cont." if kind == "acc" else "")


def kt_short(k):
    if k in ("twap@qrr", "TWAP"):
        return "TWAP"
    kind, kt = k.split(":")
    return kt + ("c" if kind == "acc" else "")


def nd(task):
    """Decimals for D: 3 (D is often a few thousandths of a half-spread), 2 on CRYPTO (D in tens of hs)."""
    return 2 if task == "CRYPTO" else 3


def orders(n):
    return f"{n:,}".replace(",", "{,}")


# ------------------------------------------------------------------ Nasdaq (PLAN_V5): N1-N3
V5 = J("V5_results.json")
assert V5["gates"]["pass"]
u = V5["settings"]["a14"]["nq"]
lv = u["levels"]
N["ubNqDays"], N["ubNqOrders"] = str(V5["days"]), orders(u["orders"])
N["ubNqTwapMean"], N["ubNqTwapCvar"] = fm(lv["TWAP"]["mean"]), fm(lv["TWAP"]["cvar95"])
N["ubNqOverMean"], N["ubNqOverCvar"] = fm(lv["TWAP + SNES"]["mean"]), fm(lv["TWAP + SNES"]["cvar95"])
N["ubNqOverCvarCI"] = ci(*lv["TWAP + SNES"]["cvar95_ci95"])
N["ubNqTwapCvarCI"] = ci(*lv["TWAP"]["cvar95_ci95"])
N["ubNqCloneCvar"], N["ubNqCloneMean"] = fm(lv["speed-matched clones"]["cvar95"]), fm(lv["speed-matched clones"]["mean"])
N["ubNqD"], N["ubNqDCI"] = fm(u["frontier"]["over"]["D"], 3), ci(*u["frontier"]["over"]["ci95"], 3)
N["ubNqCloneD"], N["ubNqCloneDCI"] = fm(u["frontier"]["clone"]["D"], 3), ci(*u["frontier"]["clone"]["ci95"], 3)
bs = u["best_schedule_by_cvar"]
N["ubNqSchedName"], N["ubNqSchedCvar"], N["ubNqSchedMean"] = kt_name(bs["name"]), fm(bs["cvar95"]), fm(bs["mean"])
T5 = V5["tests"]
for t, w in (("N1", "One"), ("N2", "Two"), ("N3", "Three")):
    N[f"ubNq{w}P"] = fp(T5[t]["p_holm"])
    N[f"ubNq{w}Res"] = "supported" if T5[t]["supported"] else "not supported"
N["ubNqNSupported"] = str(sum(T5[t]["supported"] for t in T5))
tw = lv["TWAP"]["cvar95"]
cs = u["corrected_seeds_first_draw"]
pc = u["per_seed_cvar95"]
N["ubNqCorrected"] = str(len(cs))
N["ubNqSeedsBelow"] = str(sum(pc[i] < tw - 1e-9 for i in cs))
N["ubNqSeedsAbove"] = str(sum(pc[i] > tw + 1e-9 for i in cs))
N["ubNqBeyondTwap"] = f"{100 * u['beyond_counts']['TWAP']['beyond_record_share']:.1f}"
pdD = [V5["settings"]["a14"]["per_draw"][s]["frontier"]["over"]["D"] for s in V5["settings"]["a14"]["per_draw"]]
N["ubNqDrawDLo"], N["ubNqDrawDHi"] = fm(min(pdD), 3), fm(max(pdD), 3)

# ------------------------------------------------------------------ UrgencyBench
UB = json.loads(UBF.read_text())
TK = [t for t in ("IEX-25", "IEX-26", "NQ", "NQ-HO40", "BX", "PSX", "CHIX", "CRYPTO") if "primary" in UB["tasks"].get(t, {})]
SHORT = {"IEX-25": "IEX-25", "IEX-26": "IEX-26", "NQ": "NQ", "NQ-HO40": "NQ-HO40", "BX": "BX", "PSX": "PSX",
         "CHIX": "CHIX", "CRYPTO": "CRYPTO"}
VENUE = {"IEX-25": "IEX", "IEX-26": "IEX", "NQ": "Nasdaq", "NQ-HO40": "Nasdaq", "BX": "Nasdaq BX", "PSX": "Nasdaq PSX",
         "CHIX": "CHI-X Canada", "CRYPTO": "3 crypto venues"}
PERIOD = {"IEX-25": "Jan--Oct 2025", "IEX-26": "Jun--Nov 2026", "NQ": "2019--2026", "NQ-HO40": "Dec 2025--Jun 2026",
          "BX": "Dec 2018--Jan 2020", "PSX": "Dec 2018--Jan 2020", "CHIX": "Sep 2020", "CRYPTO": "Jun--Nov 2026"}
ASSETS = {"IEX-25": "16 US stocks", "IEX-26": "the same 16", "NQ": "the same 16", "NQ-HO40": "40 other stocks",
          "BX": "the same 16", "PSX": "the same 16", "CHIX": "21 Canadian stocks", "CRYPTO": "8 coin pairs"}
N["ubNTasks"] = str(len(TK))
N["ubNOrdersTask"] = orders(UB["tasks"][TK[0]]["primary"]["orders"])
N["ubResamples"], N["ubSeed"] = orders(UB["resamples"]), str(UB["seed"])

# task table
BEY = J("UB_beyond_iex.json") if (OUT / "UB_beyond_iex.json").exists() else {}


def beyond_twap(t):
    """Share of TWAP's market orders beyond the ten recorded levels (primary setting). The IEX tasks reuse V4B/V4C TWAP
    runs, which did not log it: TWAP was re-run on the same draws for this count (UB_beyond_iex.json)."""
    v = UB["tasks"][t]["beyond_record_share"]["TWAP"]
    if v is None:
        b = BEY["tasks"][t]
        assert b["reproduces_reused_run"], t
        v = b["beyond_record_share"]
    return v


rows = []
for t in TK:
    r = UB["tasks"][t]
    p = r["primary"]
    flag = "$^\\dagger$" if r["overlap"] else ""
    rows.append(" & ".join([SHORT[t] + flag, VENUE[t], ASSETS[t], str(p["days"]), PERIOD[t], orders(p["orders"]),
                            f"{100 * beyond_twap(t):.1f}"]) + " \\\\")
(GEN / "tab_ub_tasks.tex").write_text("\n".join(rows) + "\n")

# overlay table: TWAP, best schedule, TWAP + SNES, clones, D, tests
VB, VC = J("V4B_results.json")["primary"]["tests"], J("V4C_results.json")["primary"]["tests"]


def yn(t, res):
    mark = "\\checkmark" if res["supported"] else "$\\times$"
    return t + "\\," + mark


TESTS = {"IEX-25": [yn("S1", VC["S1"]), yn("S2", VC["S2"])], "IEX-26": [yn("R1", VB["R1"])],
         "NQ": [yn("N1", T5["N1"]), yn("N2", T5["N2"])]}
TB = UB.get("tests_B", {})
for k, v in TB.items():
    TESTS.setdefault(v["task"], []).append(yn(k, v))
rows, nbelow_over = [], 0
for t in TK:
    p = UB["tasks"][t]["primary"]
    M = p["methods"]
    o, w, c = M["ov_twap_snes"], M["twap@qrr"], M["ov_twap_snes clone"]
    b = p["best_schedule_by_cvar"]
    below = o["D_ci95"][1] < 0
    nbelow_over += below
    rows.append(" & ".join([SHORT[t], fm(w["mean"]), fm(w["cvar95"]), f"{fm(M[b]['cvar95'])} ({kt_short(b)})",
                            fm(o["mean"]), f"{fm(o['cvar95'])}", fm(c["cvar95"]),
                            f"{fm(o['D'], nd(t))} {ci(*o['D_ci95'], nd(t))}", ", ".join(TESTS.get(t, ["--"]))]) + " \\\\")
(GEN / "tab_ub_tests.tex").write_text("\n".join(rows) + "\n")
N["ubOverBelowN"] = str(nbelow_over)
if TB:
    N["ubBRun"], N["ubBSupported"] = str(len(TB)), str(sum(v["supported"] for v in TB.values()))
    N["ubBDSupported"] = str(sum(v["supported"] for k, v in TB.items() if "D" in v))
    N["ubBCSupported"] = str(sum(v["supported"] for k, v in TB.items() if "D" not in v))

# ------------------------------------------------------------------ leaderboard: D by method and task
SCHED = ["twap@qrr", "vwap@qrr", "pov@qrr", "ac_cal@qrr", "ow@qrr", "cj@qrr", "ac_lo_imb@qrr", "mmm:3"]
LEARN = ["stack@qr", "stack_dr@qr", "brace@qrr", "ppo_snes@qr", "snes@qr", "es@qr", "ppo_es@qr", "ac_cem@qr",
         "ddqn_place@qr", "mopo@qrr", "rambo@qrr", "w1c_ft_it150", "ov_mmm_snes", "ov_twap_snes"]
LAB = {"twap@qrr": "TWAP", "vwap@qrr": "VWAP", "pov@qrr": "POV", "ac_cal@qrr": "AC, calibrated", "ow@qrr": "Obizhaeva--Wang",
       "cj@qrr": "Cartea--Jaimungal", "ac_lo_imb@qrr": "AC + passive (imbalance)", "mmm:3": "MMM (CVaR-optimal)",
       "stack@qr": "BRACE policy", "stack_dr@qr": "BRACE policy, day-rand.", "brace@qrr": "brace (adversarial)",
       "ppo_snes@qr": "BRACE + SNES", "snes@qr": "SNES", "es@qr": "ES", "ppo_es@qr": "PPO + ES", "ac_cem@qr": "AC + CEM",
       "ddqn_place@qr": "DDQN placement", "mopo@qrr": "MOPO", "rambo@qrr": "RAMBO", "w1c_ft_it150": "BRACE, real book (IEX)",
       "ov_mmm_snes": "MMM + SNES", "ov_twap_snes": "TWAP + SNES"}
ROWS = [k for k in SCHED + LEARN if all(k in UB["tasks"][t]["primary"]["methods"] for t in TK)]
Dm = np.array([[UB["tasks"][t]["primary"]["methods"][k]["D"] for t in TK] for k in ROWS])
Dhi = np.array([[UB["tasks"][t]["primary"]["methods"][k]["D_ci95"][1] for t in TK] for k in ROWS])
Dlo = np.array([[UB["tasks"][t]["primary"]["methods"][k]["D_ci95"][0] for t in TK] for k in ROWS])
CL = {k: [UB["tasks"][t]["primary"]["methods"].get(k + " clone") for t in TK] for k in ROWS}
below = Dhi < 0
N["ubNMethods"] = str(len(ROWS))
N["ubNLearned"] = str(sum(k in LEARN for k in ROWS))
per_task_below = below.sum(0)
N["ubBelowMax"] = str(int(per_task_below.max()))
learned_below = sorted({ROWS[i] for i, j in zip(*np.nonzero(below)) if ROWS[i] in LEARN})
N["ubLearnedBelowN"] = str(len(learned_below))
clone_below = [(k, TK[j]) for k in ROWS for j, c in enumerate(CL[k]) if c is not None and c["D_ci95"][1] < 0]
N["ubCloneBelowN"] = str(len(clone_below))

# appendix table: one row per method, one column per task, D (bold if its interval is below 0)
rows = []
for i, k in enumerate(ROWS):
    if k == LEARN[0] or (i == 0):
        rows.append("\\multicolumn{%d}{@{}l}{\\emph{%s}} \\\\" % (len(TK) + 1, "Schedules" if i == 0 else "Learned"))
    cells = []
    for j in range(len(TK)):
        s = fm(Dm[i, j], 2)
        cells.append(f"\\textbf{{{s}}}" if below[i, j] else s)
    rows.append(" & ".join([LAB[k]] + cells) + " \\\\")
rows.append("\\midrule")
rows.append(" & ".join(["Below the frontier"] + [str(int(x)) for x in per_task_below]) + " \\\\")
(GEN / "tab_ub_board.tex").write_text("\n".join(rows) + "\n")
(GEN / "tab_ub_board_head.tex").write_text(" & ".join(["Method"] + [SHORT[t] for t in TK]) + " \\\\\n")

# figure: heatmap of D (symmetric log colour scale, blue = below the frontier, red = above, grey = on it)
BLUE = ["#0f4a96", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]
RED = ["#fbd3d3", "#f49b9b", "#ec4647", "#c42f30", "#8f1f20"]
cmap = LinearSegmentedColormap.from_list("ub_div", BLUE + ["#efefef"] + RED)
lim = 10.0
norm = SymLogNorm(linthresh=0.05, linscale=0.6, vmin=-lim, vmax=lim, base=10)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(6.3, 0.19 * len(ROWS) + 0.9))
im = ax.imshow(np.clip(Dm, -lim, lim), cmap=cmap, norm=norm, aspect="auto")
for i in range(len(ROWS)):
    for j in range(len(TK)):
        v = Dm[i, j]
        rgb = cmap(norm(np.clip(v, -lim, lim)))[:3]
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        ax.text(j, i, fm(v, 2).replace("\\nneg{}", "\u2212"), ha="center", va="center", fontsize=5.6,
                color="white" if lum < 0.5 else "#1a1a1a", fontweight="bold" if below[i, j] else "normal")
        if below[i, j]:
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, lw=0.9, ec="#1a1a1a"))
ax.set_xticks(range(len(TK)), [SHORT[t] + ("$^\\dagger$" if UB["tasks"][t]["overlap"] else "") for t in TK])
ax.xaxis.tick_top()
ax.set_yticks(range(len(ROWS)), [LAB[k].replace("--", "\u2013") for k in ROWS])
ax.axhline(len([k for k in ROWS if k in SCHED]) - 0.5, color="#1a1a1a", lw=0.6)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=[-1, -0.1, 0, 0.1, 1, 10])
cb.ax.set_yticklabels(["\u22121", "\u22120.1", "0", "0.1", "1", "\u226510"])
cb.set_label("frontier regret $D$ (hs)")
cb.outline.set_linewidth(0.4)
fig.tight_layout()
fig.savefig(FIG / "fig_ub_board.pdf")
plt.close(fig)

# ------------------------------------------------------------------ tests B1-B10 one by one
TM = {"IEX-25": "IexA", "IEX-26": "IexB", "NQ": "Nq", "NQ-HO40": "Ho", "BX": "Bx", "PSX": "Psx", "CHIX": "Chix",
      "CRYPTO": "Crypto"}
for k, v in TB.items():
    N[f"ub{k}P"] = fp(v["p_holm"])
    N[f"ub{k}Res"] = "supported" if v["supported"] else "not supported"
for t in TK:
    o = UB["tasks"][t]["primary"]["methods"]["ov_twap_snes"]
    w = UB["tasks"][t]["primary"]["methods"]["twap@qrr"]
    N[f"ub{TM[t]}OverD"], N[f"ub{TM[t]}OverDCI"] = fm(o["D"], nd(t)), ci(*o["D_ci95"], nd(t))
    N[f"ub{TM[t]}OverCvar"], N[f"ub{TM[t]}TwapCvar"] = fm(o["cvar95"]), fm(w["cvar95"])
    N[f"ub{TM[t]}OverMean"], N[f"ub{TM[t]}TwapMean"] = fm(o["mean"]), fm(w["mean"])

# ------------------------------------------------------------------ every scored method (Tier A and B), clones
ALLM = sorted({k for t in TK for k in UB["tasks"][t]["primary"]["methods"]
               if not k.endswith(" clone") and not k.startswith(("ac:", "acc:"))})
N["ubAllMethods"] = str(len(ALLM))
N["ubTierBMethods"] = str(len(ALLM) - len(ROWS))
for t in TK:
    M = UB["tasks"][t]["primary"]["methods"]
    N[f"ubBelowAll{TM[t]}"] = str(sum(M[k]["D_ci95"][1] < 0 for k in ALLM if k in M))
    assert all(k in M for k in ALLM), (t, [k for k in ALLM if k not in M])
comp = [UB["tasks"][t]["completion"] for t in TK]
assert all(c[x][0] == c[x][1] for c in comp for x in c), comp
N["ubTierBRuns"] = orders(sum(c["B"][1] for c in comp) * 3)


def clone_below(k):
    return [t for t in TK if (UB["tasks"][t]["primary"]["methods"].get(k + " clone") or {"D_ci95": [0, 0]})["D_ci95"][1] < 0]


N["ubOverCloneBelowN"] = str(len(clone_below("ov_twap_snes")))
N["ubCells"] = str(len(ALLM) * len(TK))
for k, w in (("ov_twap_snes", "Over"), ("mopo@qrr", "Mopo")):
    ds = [UB["tasks"][t]["primary"]["methods"][k + " clone"]["D"] for t in clone_below(k)]
    N[f"ub{w}CloneDLo"], N[f"ub{w}CloneDHi"] = fm(min(ds), 3), fm(max(ds), 3)
    ms = [UB["tasks"][t]["primary"]["methods"][k]["D_ci95"][1] < 0 for t in clone_below(k)]
    N[f"ub{w}SelfBelowWhereCloneN"] = str(sum(ms))
N["ubMopoCloneBelowN"] = str(len(clone_below("mopo@qrr")))
N["ubOverBelowTasks"] = ", ".join(SHORT[t] for t in TK if UB["tasks"][t]["primary"]["methods"]["ov_twap_snes"]["D_ci95"][1] < 0)
N["ubOverCvarBelowTwapN"] = str(sum(UB["tasks"][t]["primary"]["methods"]["ov_twap_snes"]["cvar95"]
                                    < UB["tasks"][t]["primary"]["methods"]["twap@qrr"]["cvar95"] for t in TK))

# ------------------------------------------------------------------ stress settings (descriptive)
ST_NAME = {"flat": "flat beyond", "h60": "$h=60$\\,s", "buy": "buying"}
rows, n_st, n_below, per = [], 0, 0, {}
for t in TK:
    S = UB["tasks"][t].get("stress", {})
    first = True
    for st in ("flat", "h60", "buy"):
        if st not in S:
            continue
        M = S[st]["methods"]
        o, w, c = M["ov_twap_snes"], M["twap@qrr"], M["ov_twap_snes clone"]
        bl = o["D_ci95"][1] < 0
        n_st, n_below = n_st + 1, n_below + bl
        per.setdefault(t, []).append(bl)
        d = f"{fm(o['D'], nd(t))} {ci(*o['D_ci95'], nd(t))}"
        rows.append(" & ".join([SHORT[t] if first else "", ST_NAME[st], fm(w["mean"]), fm(w["cvar95"]), fm(o["mean"]),
                                fm(o["cvar95"]), fm(c["cvar95"]), f"\\textbf{{{d}}}" if bl else d]) + " \\\\")
        first = False
(GEN / "tab_ub_stress.tex").write_text("\n".join(rows) + "\n")
N["ubStressN"], N["ubStressBelowN"] = str(n_st), str(n_below)
N["ubStressAllBelowTasks"] = ", ".join(SHORT[t] for t in TK if len(per.get(t, [])) == 3 and all(per[t]))
N["ubStressNoneBelowTasks"] = ", ".join(SHORT[t] for t in TK if per.get(t) and not any(per[t]))

# ------------------------------------------------------------------ clone gaps (plan: reported for every learned method)
def lv(x, t):
    return f"{x:,.0f}".replace(",", "{,}") if t == "CRYPTO" else f"{x:.1f}"


rows = []
for k in ROWS:
    if k not in LEARN:
        continue
    cells = []
    for t in TK:
        M = UB["tasks"][t]["primary"]["methods"]
        c = M.get(k + " clone")
        cells.append(f"{lv(M[k]['cvar95'], t)}/{lv(c['cvar95'], t)}" if c else "--")
    rows.append(" & ".join([LAB[k]] + cells) + " \\\\")
(GEN / "tab_ub_clones.tex").write_text("\n".join(rows) + "\n")
gaps = [(UB["tasks"][t]["primary"]["methods"][k]["cvar95"] < UB["tasks"][t]["primary"]["methods"][k + " clone"]["cvar95"])
        for k in ROWS if k in LEARN for t in TK if k + " clone" in UB["tasks"][t]["primary"]["methods"]]
N["ubCloneCells"], N["ubCloneCellsLower"] = str(len(gaps)), str(sum(gaps))

# ------------------------------------------------------------------ CPU classes (amendments 6 and 7)
CC = J("UB_cpu_checks.json")
N["ubCpuSetAside"] = orders(CC["runs_set_aside_total"])
N["ubCpuRoundOne"] = orders(CC["amend6_quarantine_round1"]["moved"])
N["ubCpuRoundTwo"] = str(CC["amend6_quarantine_round2"]["moved"])
N["ubCpuRoundThree"] = str(CC["amend7_quarantine_round3"]["moved"])
N["ubCpuScanRuns"] = orders(CC["scan4_final"]["runs"])
N["ubCpuKnownHost"] = orders(CC["scan4_final"]["known_host"])
assert CC["scan4_final"]["avx_only"] == 0 and CC["scan4_final"]["host_disagree"] == 0
assert CC["scan4_final"]["groups_without_reference"] == 0
G = CC["G3d_n108_vs_stored_IEX25_rp_u25"]
N["ubGdCloneMax"] = fm(G["cloneG:ov_twap_snes_s0"]["max_abs_cost_diff_hs"], 2)
N["ubGdCloneOrders"] = orders(G["cloneG:ov_twap_snes_s0"]["orders_diff_gt_1e-3"])
_gmax = max(G['run:twap@qrr_s0']['max_abs_cost_diff_hs'], G['trun:ov_twap_snes_s0']['max_abs_cost_diff_hs'])
N["ubGdTwapMax"] = f"10^{{{int(np.ceil(np.log10(_gmax)))}}}"      # a power of ten above the largest difference

# ------------------------------------------------------------------ counts repair (188 runs re-run; integrity)
if (OUT / "UB_counts_repair.json").exists():
    CR = J("UB_counts_repair.json")
    S_, RR_ = CR["summary"], CR["runs"]
    assert not S_["missing"], S_["missing"]
    assert all("lnac@" in k for k in S_["differ"]), S_["differ"]          # only LNAC may differ (CPU-model sensitive)
    LN = {k: v for k, v in RR_.items() if "lnac@" in k}
    N["ubLnacTested"] = str(len(LN))
    N["ubLnacMeanShift"] = f"{max(abs(t['mean_is_hs'] - v['mean_is_hs'][1]) for v in LN.values() for t in v['tried']):.2f}"
    N["ubLnacUnmatched"] = str(len(S_["differ"]))
    EQ = [t for t in TK if t != "CRYPTO"]
    LD = [UB["tasks"][t]["primary"]["methods"]["lnac@qr"] for t in EQ]
    assert all(x["D_ci95"][0] > 0 for x in LD), "LNAC not above the frontier on some equity task"
    N["ubLnacDLo"], N["ubLnacDHi"] = fm(min(x["D"] for x in LD), 2), fm(max(x["D"] for x in LD), 1)
    PV = [v for k, v in RR_.items() if "pov@" in k and v.get("other_cpu_type_rerun")]
    if PV:
        N["ubPovFlip"] = str(PV[0]["tried"][0]["orders_diff_gt_1e-3"])
    REPL = set(J("UB_lnac_replacement.json")["runs"]) if (OUT / "UB_lnac_replacement.json").exists() else set()
    REPL = {k + ".parquet" for k in REPL}
    keep = {k: v for k, v in RR_.items() if k not in REPL}               # replaced runs compare with themselves: left out
    N["ubRepairRuns"] = str(S_["runs"])
    N["ubRepairReplaced"] = str(len(REPL & set(RR_)))
    N["ubRepairExact"] = str(sum(v.get("exact", False) for v in keep.values()))
    N["ubRepairPlaced"] = str(sum("counts_placed" in v for v in RR_.values()))
    N["ubRepairWithin"] = str(sum(v["status"] == "reproduces" and not v.get("exact", False) for v in keep.values()))
    f32 = [v for v in RR_.values() if v["status"] == "reproduces to float32 resolution"]
    N["ubRepairFloat"] = str(len(f32))
    if f32:
        N["ubRepairFloatMax"] = f"{max(v['max_abs_cost_diff_hs'] for v in f32):.3f}"
        N["ubRepairFloatOrders"] = str(max(v["orders_diff_gt_1e-3"] for v in f32))
        N["ubRepairFloatScale"] = orders(int(round(max(v["max_abs_cost_hs"] for v in f32), -3)))
        N["ubRepairFloatMeanMax"] = f"{max(abs(v['mean_is_hs'][0] - v['mean_is_hs'][1]) for v in f32):.0e}".replace("e-0", "\\times10^{-") + "}"

with open(GEN / "numbers_ub.tex", "w") as fh:
    fh.write("% Generated by supplementary/make_assets_ub.py from brace_v3/out. Do not edit.\n")
    for k, v in sorted(N.items()):
        name = "".join(WORDS.get(ch, ch) for ch in k)
        assert name.isalpha(), k
        fh.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")
print(f"{len(N)} benchmark numbers; tasks {TK}; tables tab_ub_*.tex; fig_ub_board.pdf")
