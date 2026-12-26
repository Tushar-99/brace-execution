"""Extension assets (review_A13 PLAN_X1.md, PLAN_X2.md): numbers, tables and a figure for the buy side, order size,
horizon, VWAP benchmark, crypto and order placement. Same conventions as make_assets.py (every number a macro).

  python make_assets_ext.py [RESULTS_DIR]   (default review_A13/out; reads X1_results.json, X2_results.json)

Writes ../generated/numbers_ext.tex, ../generated/tab_x1_cells.tex, tab_x1_deep.tex, tab_x1_vwap.tex,
tab_x2_place.tex and ../figures/fig_x1_cells.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/wd/users/s24124/BRACE_v2/review_A13/out")
ROOT = Path(__file__).resolve().parents[1]
FIG, GEN = ROOT / "figures", ROOT / "generated"
X1 = json.load(open(OUT / "X1_results.json"))
X2 = json.load(open(OUT / "X2_results.json")) if (OUT / "X2_results.json").exists() else None
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
N = {}
WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
         "8": "Eight", "9": "Nine"}


def fm(x, nd=2, sign=False):
    if round(x, nd) == 0:
        x = 0.0                                   # no negative zero
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", "\\nneg{}")


def fci(p, nd=2):
    return f"[{fm(p[0], nd, True)}, {fm(p[1], nd, True)}]"


def num(name, x, nd=2, sign=False):
    N[name] = fm(x, nd, sign)


def numci(name, s, nd=2):
    """s = {'est', 'ci95', 'p_one_sided_less'} -> \\n<name>, \\n<name>CI, \\n<name>P"""
    N[name] = fm(s["est"], nd, True)
    N[name + "CI"] = fci(s["ci95"], nd)
    N[name + "P"] = "$<$\\,0.001" if s["p_one_sided_less"] < 0.001 else f"{s['p_one_sided_less']:.3f}"


CELLS = [("rp_fresh", "Sell", "study", "3/6 min"), ("rp_fresh_buy", "Buy", "study", "3/6 min"),
         ("rp_fresh_large", "Sell", "1\\%", "3/6 min"), ("rp_fresh_buy_large", "Buy", "1\\%", "3/6 min"),
         ("rp_fresh_long", "Sell", "study", "15 min"), ("rp_fresh_long_buy", "Buy", "study", "15 min"),
         ("rp_fresh_long_large", "Sell", "1\\%", "15 min"), ("rp_fresh_long_buy_large", "Buy", "1\\%", "15 min"),
         ("rp_crypto", "Sell", "study", "3/6 min"), ("rp_crypto_buy", "Buy", "study", "3/6 min")]
KEY = {"rp_fresh": "Sell", "rp_fresh_buy": "Buy", "rp_fresh_large": "SellLarge", "rp_fresh_buy_large": "BuyLarge",
       "rp_fresh_long": "SellLong", "rp_fresh_long_buy": "BuyLong", "rp_fresh_long_large": "SellLongLarge",
       "rp_fresh_long_buy_large": "BuyLongLarge", "rp_crypto": "CryptoSell", "rp_crypto_buy": "CryptoBuy"}
LEARN = ["plain BRACE", "BRACE (adversary)", "BRACE + SNES", "Double DQN placement", "posterior ensemble",
         "twin (no adversary)"]


def cell(c, rule="registered"):
    r = X1.get(f"{c}|{rule}")
    return None if (r is None or r.get("missing")) else r


def holm_p(q, c, rule="registered"):
    v = X1.get(f"holm|{q}|{rule}", {}).get(c)
    return 1.0 if v is None else v


def label(c, side, size, hor):
    v = "Crypto" if "crypto" in c else "IEX"
    sz = "" if size == "study" else ", 1\\%"
    h = hor.replace(" min", r"\,min")
    return f"{v} {side.lower()}{sz}, {h}"


# ------------------------------------------------------------------------------- Table: every cell, registered rule
lines = []
for c, side, size, hor in CELLS:
    r = cell(c)
    if r is None:
        lines.append(f"{label(c, side, size, hor)} & \\multicolumn{{5}}{{c}}{{(not available)}} \\\\")
        continue
    q = r["is_hs"]
    tw = q["methods"]["TWAP"]
    q1 = q["Q1_plainBRACE_minus_TWAP_cvar"]
    q2 = q.get("Q2_SNES_minus_cloneG_cvar")
    q4 = q["Q4_adversary_minus_twin_cvar"]
    Ds = {m: q["methods"][m]["D"] for m in LEARN}
    best = min(Ds, key=lambda m: Ds[m]["est"])
    below = [m for m in LEARN if f"{c}|{m}" in X1.get("Q3_below_frontier|registered", {})]
    k = KEY[c]
    numci(f"xOne{k}", q1)
    numci(f"xFour{k}", q4)
    if q2:
        numci(f"xTwo{k}", q2)
    num(f"xTwapCvar{k}", tw["cvar"])
    num(f"xTwapMean{k}", tw["mean"])
    num(f"xOneRel{k}", -100 * q1["est"] / tw["cvar"], 0)          # tail gain as % of TWAP's tail (horizon comparison)
    num(f"xBestD{k}", Ds[best]["est"], 2, True)
    lines.append(f"{label(c, side, size, hor)} & {fm(tw['cvar'], 1)} & {fm(q1['est'], 2, True)} {fci(q1['ci95'])} & "
                 + (f"{fm(q2['est'], 2, True)} {fci(q2['ci95'])}" if q2 else "--")
                 + f" & {fm(q4['est'], 2, True)} {fci(q4['ci95'])} & {fm(Ds[best]['est'], 2, True)} \\\\")
    if c == "rp_fresh_long_buy_large":
        lines.append("\\midrule")
(GEN / "tab_x1_cells.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------- Table: deep book (large, crypto)
lines = []
for c, side, size, hor in CELLS:
    r = cell(c, "deep")
    if r is None:
        continue
    q = r["is_hs"]
    tw, pb = q["methods"]["TWAP"], q["methods"]["plain BRACE"]
    q1, q4 = q["Q1_plainBRACE_minus_TWAP_cvar"], q["Q4_adversary_minus_twin_cvar"]
    venue = "crypto" if "crypto" in c else "IEX"
    k = KEY[c] + "Deep"
    numci(f"xOne{k}", q1, 1)
    num(f"xTwapMean{k}", tw["mean"], 1)
    num(f"xPlainMean{k}", pb["mean"], 1)
    lines.append(f"{venue} & {side} & {size} & {hor} & {fm(tw['mean'], 1)} / {fm(tw['cvar'], 1)} & "
                 f"{fm(pb['mean'], 1)} / {fm(pb['cvar'], 1)} & {fm(q1['est'], 1, True)} {fci(q1['ci95'], 1)} & "
                 f"{fm(q4['est'], 1, True)} {fci(q4['ci95'], 1)} \\\\")
(GEN / "tab_x1_deep.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------- Table: benchmark (IS vs VWAP)
lines = []
for c in ("rp_fresh", "rp_fresh_buy"):
    r = cell(c)
    if r is None:
        continue
    side = "Sell" if c == "rp_fresh" else "Buy"
    for m, lab in (("TWAP", "TWAP"), ("KL-robust AC", "KL-robust AC"), ("plain BRACE", "BRACE"),
                   ("BRACE + SNES", "BRACE + SNES"), ("BRACE (adversary)", "\\texttt{brace}")):
        a, b = r["is_hs"]["methods"][m], r["vwap_hs"]["methods"][m]
        lines.append(f"{side} & {lab} & {fm(a['mean'])} & {fm(a['cvar'])} & {fm(b['mean'])} & {fm(b['cvar'])} \\\\")
        k = KEY[c] + {"TWAP": "Twap", "KL-robust AC": "Kl", "plain BRACE": "Plain", "BRACE + SNES": "Snes",
                      "BRACE (adversary)": "Brace"}[m]
        num(f"xIsCvar{k}", a["cvar"])
        num(f"xVwCvar{k}", b["cvar"])
    if c == "rp_fresh":
        lines.append("\\midrule")
(GEN / "tab_x1_vwap.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------- text macros for specific findings
for c in ("rp_fresh", "rp_fresh_buy"):
    r = cell(c)
    if r is None:
        continue
    k = KEY[c]
    tw = r["is_hs"]["methods"]["twin (no adversary)"]
    numci(f"xTwinD{k}", tw["D"])
    pc = r["is_hs"].get("plainBRACE_minus_cloneG_cvar")
    if pc:
        numci(f"xPlainClone{k}", pc)
    q4m = r["is_hs"]["Q4_adversary_minus_twin_mean"]
    numci(f"xFourMean{k}", q4m)
    vw = r["vwap_hs"]["methods"]
    lowest = min(vw, key=lambda m: vw[m]["cvar"])
    N[f"xVwLowest{k}"] = lowest
for c in [c for c, *_ in CELLS]:
    r = cell(c)
    if r is None:
        continue
    k = KEY[c]
    ms, fr = r["is_hs"]["methods"], r["is_hs"]["ac_frontier"]
    num(f"xAcMinCvar{k}", min(v["cvar"] for v in fr.values()))
    num(f"xSnesCvar{k}", ms["BRACE + SNES"]["cvar"]); num(f"xPlainCvar{k}", ms["plain BRACE"]["cvar"])
    num(f"xKlCvar{k}", ms["KL-robust AC"]["cvar"])
    lowest = min(ms, key=lambda m: ms[m]["cvar"])
    N[f"xLowestTail{k}"] = {"BRACE + SNES": "\\snes{}", "plain BRACE": "the BRACE policy"}.get(lowest, lowest)
    num(f"xNLowerTailThanAc{k}", sum(1 for m in LEARN if ms[m]["cvar"] < min(v["cvar"] for v in fr.values())), 0)
    num(f"xSnesMinusAcMin{k}", ms["BRACE + SNES"]["cvar"] - min(v["cvar"] for v in fr.values()), 2, True)
# SNES's tail rank over the six IEX cells in which a learned method beats TWAP (not the 1 %, 3/6-min cells)
_iex = ["rp_fresh", "rp_fresh_buy", "rp_fresh_long", "rp_fresh_long_buy", "rp_fresh_long_large", "rp_fresh_long_buy_large"]
_rank1 = [c for c in _iex if cell(c) and min(cell(c)["is_hs"]["methods"], key=lambda m: cell(c)["is_hs"]["methods"][m]["cvar"])
          == "BRACE + SNES"]
_gap = {c: cell(c)["is_hs"]["methods"]["BRACE + SNES"]["cvar"] - min(v["cvar"] for v in cell(c)["is_hs"]["ac_frontier"].values())
        for c in _iex if cell(c)}
num("xSnesRankOneN", len(_rank1), 0); num("xSnesRankCells", len(_gap), 0)
num("xSnesBelowAcN", sum(1 for g in _gap.values() if g < 0), 0)
num("xSnesAcGapLo", min(_gap.values()), 2, True); num("xSnesAcGapHi", max(_gap.values()), 2, True)
_long = [c for c in _iex if "long" in c]
num("xSnesAcGapLongLo", min(_gap[c] for c in _long), 2, True); num("xSnesAcGapLongHi", max(_gap[c] for c in _long), 2, True)
_hb = X1.get("Q3_below_frontier|registered", {}).get("rp_fresh_buy|twin (no adversary)")
N["xTwinBuyHolm"] = (f"which survives Holm correction over all cells and methods (adjusted $p={_hb:.3f}$)" if _hb is not None
                     else "which does not survive Holm correction over all cells and methods")
q5 = X1.get("Q5_buy_minus_sell", {}).get("rp_fresh|registered", {}).get("is_hs", {})
if q5:
    numci("xQFiveTwapCvar", q5["TWAP"]["cvar_buy_minus_sell"])
    numci("xQFiveTwapMean", q5["TWAP"]["mean_buy_minus_sell"])
    sig = [m for m, v in q5.items() if v["mean_buy_minus_sell"]["ci95"][0] > 0 or v["mean_buy_minus_sell"]["ci95"][1] < 0
           or v["cvar_buy_minus_sell"]["ci95"][0] > 0 or v["cvar_buy_minus_sell"]["ci95"][1] < 0]
    num("xQFiveNSig", len(sig), 0)
    num("xQFiveN", len(q5), 0)

# ------------------------------------------------------------------------------- crypto in bps (ticks differ by orders of magnitude across books)
for c in ("rp_crypto", "rp_crypto_buy"):
    for rule, suf in (("registered", ""), ("deep", "Deep")):
        r = cell(c, rule)
        if r is None:
            continue
        q = r["is_bps"]
        k = KEY[c] + suf
        numci(f"xOne{k}Bps", q["Q1_plainBRACE_minus_TWAP_cvar"])
        numci(f"xFour{k}Bps", q["Q4_adversary_minus_twin_cvar"])
        ms = q["methods"]
        num(f"xTwapCvar{k}Bps", ms["TWAP"]["cvar"]); num(f"xPlainCvar{k}Bps", ms["plain BRACE"]["cvar"])
        num(f"xSnesCvar{k}Bps", ms["BRACE + SNES"]["cvar"]); num(f"xKlCvar{k}Bps", ms["KL-robust AC"]["cvar"])
        num(f"xBraceCvar{k}Bps", ms["BRACE (adversary)"]["cvar"]); num(f"xTwinCvar{k}Bps", ms["twin (no adversary)"]["cvar"])
        num(f"xNDays{k}", r["n_days"], 0)

# ------------------------------------------------------------------------------- buy minus sell (post hoc, PLAN_X1_SIDE.md)
XS = json.load(open(OUT / "X1_side_results.json")) if (OUT / "X1_side_results.json").exists() else None
SIDE = [("rp_fresh", "Base", "IEX, study size, 3/6 min"), ("rp_fresh_long", "Long", "IEX, study size, 15 min"),
        ("rp_fresh_long_large", "LongLarge", "IEX, 1\\%, 15 min"), ("rp_fresh_large", "Large", "IEX, 1\\%, 3/6 min"),
        ("rp_crypto", "Crypto", "crypto, study size, 3/6 min (bps)")]
SIDEQ = [("I1_plainBRACE_minus_TWAP_cvar", "One", "Tail gain of BRACE over TWAP (C1)"),
         ("I2_plainBRACE_minus_TWAP_mean", "Two", None),
         ("I3_SNES_minus_cloneG_cvar", "Three", "Tail gain of \\snes{} beyond its own speed (H\\_A)"),
         ("I4_adversary_minus_twin_cvar", "Four", None)]


def p2(p):
    return "$<$\\,0.001" if p < 0.001 else f"{p:.3f}"


if XS is not None:
    rows = []
    for q, qk, title in SIDEQ:
        if title:
            if rows:
                rows.append("\\midrule")
            rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for rule, suf in (("registered", ""), ("deep", "Deep")):
            holm_q = XS.get(f"holm|{q}|{rule}", {})
            done = []
            for c, k, lab in SIDE:
                r = XS["pairs"].get(f"{c}|{rule}")
                if r is None:
                    continue
                v = r["is_bps" if c.startswith("rp_crypto") else "is_hs"][q]
                if "buy_minus_sell" not in v:
                    continue
                b, name = v["buy_minus_sell"], f"xSide{qk}{k}{suf}"
                N[name] = fm(b["est"], 2, True); N[name + "CI"] = fci(b["ci95"]); N[name + "P"] = p2(b["p_two_sided"])
                N[name + "Holm"] = p2(holm_q[c])
                N[name + "Sell"] = fm(v["sell"], 2, True); N[name + "Buy"] = fm(v["buy"], 2, True)
                done.append(c)
                if title and rule == "registered":
                    rows.append(f"{lab} & {fm(v['sell'], 2, True)} & {fm(v['buy'], 2, True)} & {fm(b['est'], 2, True)} & "
                                f"{fci(b['ci95'])} & {p2(b['p_two_sided'])} ({p2(holm_q[c])}) \\\\")
            if done:
                num(f"xSide{qk}N{suf}", len(done), 0)
                num(f"xSide{qk}NSig{suf}", sum(1 for c in done if holm_q[c] < 0.05), 0)
                N[f"xSide{qk}MinHolm{suf}"] = p2(min(holm_q[c] for c in done))
    (GEN / "tab_x1_side.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------------------- headline counts
n_reg = [c for c, *_ in CELLS if cell(c)]
num("xNCells", len(n_reg), 0)
q1sig = [c for c in n_reg if holm_p("Q1_plainBRACE_minus_TWAP_cvar", c) < 0.05]
num("xNOneSig", len(q1sig), 0)
q2sig = [c for c in n_reg if holm_p("Q2_SNES_minus_cloneG_cvar", c) < 0.05]
num("xNTwoSig", len(q2sig), 0)
q4sig = [c for c in n_reg if holm_p("Q4_adversary_minus_twin_cvar", c) < 0.05]
num("xNFourSig", len(q4sig), 0)
num("xNBelow", len(X1.get("Q3_below_frontier|registered", {})), 0)
num("xNBelowTests", X1.get("Q3_n_tests|registered", 0), 0)
g = X1.get("gate_reproducibility", {})
for k, v in g.items():
    if isinstance(v, dict) and "compared" in v:
        num("xGate" + "".join(w.capitalize() for w in k.replace("_vs_", " ").replace("_", " ").split()), v["compared"], 0)

# ------------------------------------------------------------------------------- Figure: plain BRACE minus TWAP per cell
fig, ax = plt.subplots(figsize=(6.6, 2.3))
labs, est, lo, hi, cols = [], [], [], [], []
for c, side, size, hor in CELLS:
    r = cell(c)
    if r is None:
        continue
    q = r["is_hs"]["Q1_plainBRACE_minus_TWAP_cvar"]
    labs.append(f"{'crypto' if 'crypto' in c else 'IEX'}\n{side.lower()}, {size.replace(chr(92), '')}\n{hor}")
    est.append(q["est"]); lo.append(q["ci95"][0]); hi.append(q["ci95"][1])
    cols.append("#1f5fa8" if side == "Sell" else "#d9730d")
x = range(len(labs))
ax.bar(x, est, color=cols, alpha=0.85, width=0.6)
ax.errorbar(x, est, yerr=[[e - l for e, l in zip(est, lo)], [h - e for e, h in zip(est, hi)]], fmt="none",
            ecolor="black", lw=0.7, capsize=2)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, fontsize=6)
ax.set_ylabel("CVaR95: BRACE $-$ TWAP (hs)")
fig.tight_layout()
fig.savefig(FIG / "fig_x1_cells.pdf"); plt.close(fig)

# ------------------------------------------------------------------------------- Table: placement (X2)
if X2:
    P = ["TWAP MO", "TWAP L1 re-post", "TWAP CAP", "TWAP L1 KEEP", "TWAP L1 KEEP+CAP", "AC2 MO",
         "AC-LO re-post (study)", "AC2 CAP", "AC2 L1 KEEP", "AC2 L1 KEEP+CAP", "arm27 (new actions)",
         "arm21 (study actions)"]
    LAB = {"TWAP MO": "TWAP, market orders", "TWAP L1 re-post": "TWAP, best ask, re-post",
           "TWAP CAP": "TWAP, capped (CAP)", "TWAP L1 KEEP": "TWAP, best ask, KEEP",
           "TWAP L1 KEEP+CAP": "TWAP, KEEP + CAP", "AC2 MO": "AC $\\kappa T=2$, market orders",
           "AC-LO re-post (study)": "AC-LO (study), re-post", "AC2 CAP": "AC $\\kappa T=2$, CAP",
           "AC2 L1 KEEP": "AC $\\kappa T=2$, KEEP", "AC2 L1 KEEP+CAP": "AC $\\kappa T=2$, KEEP + CAP",
           "arm27 (new actions)": "BRACE, 27 actions (5)", "arm21 (study actions)": "BRACE, 21 actions (5)"}
    cols = ["rp_fresh|registered", "rp_fresh|tt", "rp_fresh|deep", "rp_fresh_buy|registered", "rp_fresh_long|registered"]
    lines = []
    for m in P:
        row = [LAB[m]]
        for k in cols:
            v = X2.get(k, {}).get("methods", {}).get(m)
            row.append(f"{fm(v['mean'])} / {fm(v['cvar'], 1)}" if isinstance(v, dict) else "--")
        lines.append(" & ".join(row) + " \\\\")
        if m in ("TWAP L1 KEEP+CAP", "AC2 L1 KEEP+CAP"):
            lines.append("\\midrule")
    (GEN / "tab_x2_place.tex").write_text("\n".join(lines) + "\n")
    for k in cols + ["rp_fresh_buy|tt", "rp_fresh_buy|deep", "rp_fresh_long_buy|registered"]:
        con = X2.get(k, {}).get("contrasts", {})
        kk = "".join(w.capitalize() for w in k.replace("rp_fresh", "fresh").replace("|", " ").replace("_", " ").split())
        for lab, nm in (("Q1 TWAP KEEP - re-post", "Keep"), ("Q2 TWAP CAP - MO", "Cap"), ("Q4 arm27 - arm21", "Arm")):
            if lab in con:
                numci(f"xx{nm}Mean{kk}", con[lab]["mean"])
                numci(f"xx{nm}Cvar{kk}", con[lab]["cvar"])
        sh = con.get("Q4 action shares", {}).get("arm27 (new actions)")
        if sh:
            num(f"xxShareCapKeep{kk}", 100 * (sh.get("CAP", 0) + sh.get("KEEP", 0)), 1)
    num("xxNBelow", len(X2.get("Q3_below_frontier_holm", {})), 0)
    for k in ("rp_fresh|registered", "rp_fresh_buy|registered", "rp_fresh|tt", "rp_fresh_buy|tt", "rp_fresh|deep",
              "rp_fresh_buy|deep", "rp_fresh_long|registered", "rp_fresh_long_buy|registered"):
        ms = X2.get(k, {}).get("methods", {})
        kk = "".join(w.capitalize() for w in k.replace("rp_fresh", "fresh").replace("|", " ").replace("_", " ").split())
        a27, a21 = ms.get("arm27 (new actions)"), ms.get("arm21 (study actions)")
        if isinstance(a27, dict) and isinstance(a21, dict):
            num(f"xxArmPct{kk}", 100 * (a27["mean"] - a21["mean"]) / a21["mean"], 0, True)
        for lab, nm in (("TWAP L1 re-post", "TwapLone"), ("TWAP CAP", "TwapCap"), ("AC2 CAP", "AcCap")):
            v = ms.get(lab)
            if isinstance(v, dict) and v.get("forced_final_share") is not None:
                num(f"xxForced{nm}{kk}", 100 * v["forced_final_share"], 0)
    arm_means = [X2[k]["contrasts"]["Q4 arm27 - arm21"]["mean"]["est"] for k in X2
                 if "|" in k and isinstance(X2[k], dict) and "Q4 arm27 - arm21" in X2[k].get("contrasts", {})]
    arm_sig = [X2[k]["contrasts"]["Q4 arm27 - arm21"]["mean"]["ci95"][1] < 0 for k in X2
               if "|" in k and isinstance(X2[k], dict) and "Q4 arm27 - arm21" in X2[k].get("contrasts", {})]
    num("xxArmNCells", len(arm_means), 0); num("xxArmNLower", sum(arm_sig), 0)
    num("xxArmMeanMin", min(arm_means), 2, True); num("xxArmMeanMax", max(arm_means), 2, True)
    num("xxArmGainLo", -max(arm_means), 2); num("xxArmGainHi", -min(arm_means), 2)      # gains as positive numbers
    num("xxNBelowTests", X2.get("Q3_n_tests", 0), 0)

# ------------------------------------------------------------------------------- the study's kappa range
kr = json.load(open("/wd/users/s24124/BRACE_v2/full_implementation/results/prior/kappa_range.json"))
num("kRef", kr["k_ref"]); num("kLo", kr["k_lo"], 1); num("kHi", kr["k_hi"], 1)

# ------------------------------------------------------------------------------- kappa = 6 values (as first reported)
K6 = Path(sys.argv[2]) if len(sys.argv) > 2 else None
if K6 is not None:
    e5k = json.load(open(K6 / "E5_results.json"))["is_hs"]["stack@qr"]
    numci("kapSixCOne", {"est": e5k["C1_cvar_minus_twap"], "ci95": e5k["C1_ci95"], "p_one_sided_less": e5k["C1_p_one_sided"]})
    ha = json.load(open(K6 / "F3_results.json"))["is_hs"]["H_A"]
    numci("kapSixHA", {"est": ha["cvar_policy_minus_cloneG"], "ci95": ha["ci95"], "p_one_sided_less": ha["p_one_sided"]})
    hb = json.load(open(K6 / "F15_results.json"))["is_hs"]["heldout"]
    numci("kapSixHB", {"est": hb["cvar_brace_minus_noadv"], "ci95": hb["ci95"], "p_one_sided_less": hb["p_one_sided"]})
    e5d = json.load(open(K6 / "E5_results.json"))["is_hs"]["stack@qr"]
    num("kapSixCTwoD", e5d["C2_D_vs_F_AC"], 2, True)

# ------------------------------------------------------------------------------- W1: where the gains come from (post hoc)
W1 = json.load(open(OUT / "W1_results.json")) if (OUT / "W1_results.json").exists() else None
if W1 is not None:
    WM = {"Plain": "plain BRACE", "Snes": "BRACE + SNES", "Kl": "KL-robust AC", "Cal": "AC (calibrated)"}
    QK = {"q50": "Med", "q75": "QSevenFive", "q90": "QNineZero", "q95": "QNineFive", "q99": "QNineNine"}
    for mk, lab in WM.items():
        m = W1["methods"][lab]
        for q, qn in QK.items():
            s = m[q]["minus_twap"]
            N[f"w{mk}{qn}"] = fm(s["est"], 2, True); N[f"w{mk}{qn}CI"] = fci(s["ci95"])
        for i in range(1, 6):
            s = m[f"adverse_q{i}"]["minus_twap"]
            N[f"w{mk}Adv{WORDS[str(i)]}"] = fm(s["est"], 2, True); N[f"w{mk}Adv{WORDS[str(i)]}CI"] = fci(s["ci95"])
        for i in range(1, 4):
            s = m[f"vol_t{i}"]["minus_twap"]
            N[f"w{mk}Vol{WORDS[str(i)]}"] = fm(s["est"], 2, True); N[f"w{mk}Vol{WORDS[str(i)]}CI"] = fci(s["ci95"])
        N[f"w{mk}Mean"] = fm(m["mean"]["minus_twap"]["est"], 2, True)
    for i in (1, 5):
        num(f"wAdvMove{WORDS[str(i)]}", W1["stratum_mean_adverse_hs"][f"adverse_q{i}"], 1, True)
    num("wNOrders", W1["n_orders"], 0); num("wR", W1["R"], 0)
    for key, name in (("snes_minus_min_ac_cvar", "wSnesMinusAcMin"), ("snes_minus_kl_cvar", "wSnesMinusKl"),
                      ("snes_minus_kl_mean", "wSnesMinusKlMean"), ("plain_minus_cal_cvar", "wPlainMinusCal"),
                      ("plain_minus_cal_mean", "wPlainMinusCalMean")):
        N[name] = fm(W1[key]["est"], 2, True); N[name + "CI"] = fci(W1[key]["ci95"])
    acc = json.load(open(OUT / "F3ACC_results.json"))
    num("wAccSixCvar", acc["acc"]["acc:6"]["cvar"]); num("wAccSixMean", acc["acc"]["acc:6"]["mean"])
    num("wSnesCvar", acc["ppo_snes@qr"]["cvar"]); num("wSnesMean", acc["ppo_snes@qr"]["mean"])

    # Figure: (a) quantile profile, (b) by adverse price move; method minus TWAP, 95% intervals
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    show = [("plain BRACE", "BRACE", "#1f5fa8"), ("BRACE + SNES", "BRACE + SNES", "#0b7a75"),
            ("KL-robust AC", "KL-robust AC (classical)", "#9a9a9a")]
    panels = [(axs[0], list(QK), ["median", "75th", "90th", "95th", "99th"], "(a) Cost percentile"),
              (axs[1], [f"adverse_q{i}" for i in range(1, 6)],
               ["rose\nmost", "rose", "flat", "fell", "fell\nmost"], "(b) Price move during the order")]
    for ax, keys, ticks, title in panels:
        wdt = 0.26
        for j, (lab, leg, col) in enumerate(show):
            m = W1["methods"][lab]
            est = [m[k]["minus_twap"]["est"] for k in keys]
            lo = [m[k]["minus_twap"]["ci95"][0] for k in keys]; hi = [m[k]["minus_twap"]["ci95"][1] for k in keys]
            x = [i + (j - 1) * wdt for i in range(len(keys))]
            ax.bar(x, est, width=wdt, color=col, label=leg)
            ax.errorbar(x, est, yerr=[[e - l for e, l in zip(est, lo)], [h - e for e, h in zip(est, hi)]], fmt="none",
                        ecolor="black", lw=0.6, capsize=1.5)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(ticks, fontsize=6.5)
        ax.set_title(title, loc="left")
    axs[0].set_ylabel("Cost minus TWAP (hs)")
    axs[0].legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_w1_where.pdf"); plt.close(fig)

with open(GEN / "numbers_ext.tex", "w") as fh:
    fh.write("% Generated by supplementary/make_assets_ext.py from X1_results.json / X2_results.json. Do not edit.\n")
    for k, v in sorted(N.items()):
        name = "".join(WORDS.get(ch, ch) for ch in k)
        assert name.isalpha(), k
        fh.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")
print(f"{len(N)} extension numbers, tables and fig_x1_cells.pdf written")
