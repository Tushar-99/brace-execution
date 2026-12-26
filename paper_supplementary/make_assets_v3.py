"""Follow-up assets (brace_v3 plans PLAN_V3*.md, PLAN_V3_W1c*.md, PLAN_V4_overlay.md): numbers, tables and a figure for
the follow-up section. Same conventions as make_assets.py: every number in the text is a macro.

  python make_assets_v3.py [V3_OUT]   (default /wd/users/s24124/brace_v3/out)

Reads the v3 test files (phase1_tests.json, T5T6 ... T15T17.json, T18T20.json), the level tables (levels_*.csv,
W1c/deep_comparison.csv, W2a_groups.csv) and the refill measurements (W4b/res_*.json). Writes
../generated/numbers_v3.tex, tab_v3_tests.tex, tab_v3_deep.tex, tab_v3_reg.tex, tab_v3_adv.tex, tab_v3_attack.tex,
tab_v4.tex (when T18T20.json exists) and ../figures/fig_v3_frontier.pdf.
Levels are reported side by side (mean, CVaR95, day-clustered 95% intervals); tests by their Holm-adjusted p.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/wd/users/s24124/brace_v3/out")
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
    """Holm or raw p for the text: '< 0.001' style, two significant decimals otherwise."""
    if p < 0.0001:
        return "$<$\\,0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def lv(df, label):
    r = df.loc[df.policy == label]
    assert len(r) == 1, (label, list(df.policy))
    return r.iloc[0]


def ci(lo, hi, nd=2):
    return f"[{fm(lo, nd)}, {fm(hi, nd)}]"


# ------------------------------------------------------------------ level tables
L = {h: pd.read_csv(OUT / f"levels_W1_{h}.csv") for h in ("h0", "h10", "h60", "hinf")}
L["h0"] = pd.read_csv(OUT / "W1c/deep_comparison.csv")          # = levels_W1_h0 + the W1c row (checked below)
_chk = pd.read_csv(OUT / "levels_W1_h0.csv")
for _, r in _chk.iterrows():
    assert abs(lv(L["h0"], r.policy).cvar95_hs - r.cvar95_hs) < 1e-9
REG = pd.read_csv(OUT / "levels_fresh_reg.csv")
W5 = {m: pd.read_csv(OUT / f"levels_W5_h{m}.csv") for m in (30, 60)}
U15 = {s: pd.read_csv(OUT / f"levels_W2b_{s}.csv") for s in ("sell", "buy")}
T = {**J("phase1_tests.json"), **J("T5T6.json"), **J("T7T8.json"), **J("T9T10.json"), **J("T11.json"),
     **J("T12.json"), **J("T13.json"), **J("T14.json")}
W1C = J("T15T17.json")
V4 = J("T18T20.json") if (OUT / "T18T20.json").exists() else None

# names: v3 file label -> paper label
NAMES = {"TWAP": "TWAP", "AC kT=1": "AC $\\kappa T=1$", "AC kT=3": "AC $\\kappa T=3$", "AC kT=6": "AC $\\kappa T=6$",
         "MMM kT=3": "MMM $\\kappa T=3$", "BRACE": "BRACE", "equal-budget BRACE": "BRACE, equal budget",
         "BRACE + SNES": "\\snes{}", "adversarial BRACE (s0-4)": "BRACE (adversary)",
         "no-adversary twin (s0-4)": "twin (no adversary)", "W6 BRACE (CVaR-optimal prior)": "BRACE, CVaR-optimal prior",
         "VWAP-trained BRACE": "BRACE, VWAP objective", "W1c BRACE (trained on the deep book)": "BRACE, trained on the real book"}
RUNS = {"BRACE": 10, "equal-budget BRACE": 10, "BRACE + SNES": 5, "adversarial BRACE (s0-4)": 5,
        "no-adversary twin (s0-4)": 5, "W6 BRACE (CVaR-optimal prior)": 10, "VWAP-trained BRACE": 10,
        "W1c BRACE (trained on the deep book)": 10}


SHORTKEY = {"W1c BRACE (trained on the deep book)": "Real", "W6 BRACE (CVaR-optimal prior)": "Prior",
            "VWAP-trained BRACE": "Vwap", "equal-budget BRACE": "Eqb", "adversarial BRACE (s0-4)": "Adv",
            "no-adversary twin (s0-4)": "Twin", "BRACE + SNES": "Snes", "MMM kT=3": "Mmm", "AC kT=1": "AcOne",
            "AC kT=3": "AcThree", "AC kT=6": "AcSix"}


def key(label):
    if label in SHORTKEY:
        return SHORTKEY[label]
    return "".join(ch for ch in label.title() if ch.isalnum())


# ---- Table: real ten-level book, levels by refill half-life
order = ["TWAP", "AC kT=1", "AC kT=3", "AC kT=6", "MMM kT=3", "BRACE", "equal-budget BRACE",
         "W1c BRACE (trained on the deep book)", "BRACE + SNES", "adversarial BRACE (s0-4)", "no-adversary twin (s0-4)",
         "W6 BRACE (CVaR-optimal prior)"]
w1c_by_h = W1C["w1c_levels_by_half_life"]
rows = []
for p in order:
    r0 = lv(L["h0"], p)
    cells = [f"{NAMES[p]}", str(int(r0.runs)), f"{fm(r0.mean_hs)}", f"{fm(r0.cvar95_hs)} {ci(r0.cvar_lo, r0.cvar_hi)}"]
    for h in ("h10", "h60", "hinf"):
        if p.startswith("W1c"):
            cells.append(fm(w1c_by_h[h]["cvar95"]))
        elif (L[h].policy == p).any():
            cells.append(fm(lv(L[h], p).cvar95_hs))
        else:
            cells.append("--")
    if p in ("MMM kT=3", "W1c BRACE (trained on the deep book)"):
        rows.append("\\addlinespace[2pt]")
    rows.append(" & ".join(cells) + " \\\\")
if V4:
    lvl = pd.DataFrame(V4["levels"])
    r = lvl[(lvl.condition == "fresh_deep_h0") & (lvl.row == "overlay")].iloc[0]
    cells = ["TWAP\\,+\\,SNES (overlay)", str(int(r.runs)), fm(r.mean_hs), f"{fm(r.cvar95_hs)} {ci(r.cvar_lo, r.cvar_hi)}"]
    for c in ("fresh_deep_h10", "fresh_deep_h60", "fresh_deep_hinf"):
        q = lvl[(lvl.condition == c) & (lvl.row == "overlay")]
        cells.append(fm(q.iloc[0].cvar95_hs) if len(q) else "--")
    rows.append("\\addlinespace[2pt]")
    rows.append(" & ".join(cells) + " \\\\")
    q = lvl[(lvl.condition == "fresh_deep_h0_xa") & (lvl.row == "overlay")]
    if len(q):
        r = q.iloc[0]
        rows.append(" & ".join(["MMM\\,+\\,SNES (overlay)", str(int(r.runs)), fm(r.mean_hs),
                                f"{fm(r.cvar95_hs)} {ci(r.cvar_lo, r.cvar_hi)}", "--", "--", "--"]) + " \\\\")
(GEN / "tab_v3_deep.tex").write_text("\n".join(rows) + "\n")

for p in order:
    r = lv(L["h0"], p)
    k = key(p)
    N[f"vD{k}Mean"], N[f"vD{k}Cvar"] = fm(r.mean_hs), fm(r.cvar95_hs)
    N[f"vD{k}CvarCI"] = ci(r.cvar_lo, r.cvar_hi)
hinf = [lv(L["hinf"], p).cvar95_hs for p in L["hinf"].policy if p in order]
N["vHinfLo"], N["vHinfHi"] = fm(min(hinf), 1), fm(max(hinf), 1)
for h in ("h10", "h60", "hinf"):
    N[f"vWOneC{key(h)}Cvar"] = fm(w1c_by_h[h]["cvar95"])
N["vWOneCRegCvar"], N["vWOneCRegMean"] = fm(w1c_by_h["registered"]["cvar95"]), fm(w1c_by_h["registered"]["mean"])

# share of orders with a market order beyond the ten recorded levels (h = 0 and h = inf)
def beyond(h, run):
    f = pd.read_parquet(OUT / "W1/rp_fresh" / h / f"{run}.parquet", columns=["beyond_real"])
    return 100 * f.beyond_real.mean()
N["vBeyondTwapHZero"] = f"{beyond('h0', 'run:twap@qrr_s0'):.0f}"
snes_b = [beyond("h0", f"run:ppo_snes@qr_s{i}") for i in range(5)]
N["vBeyondSnesHZero"] = f"{sum(snes_b) / len(snes_b):.0f}"
inf_b = [beyond("hinf", "run:twap@qrr_s0")]
N["vBeyondTwapHinf"] = f"{inf_b[0]:.0f}"

# ---- refill measurements (W4b)
hl = {}
for f in sorted(glob.glob(str(OUT / "W4b/res_*.json"))):
    d = json.loads(Path(f).read_text())
    hl[d["ticker"]] = d["half_life_s"]
N["vRefillStocks"] = str(len(hl))
N["vRefillNoHalf"] = str(sum(v is None for v in hl.values()))
N["vRefillDays"] = str(json.loads(Path(f).read_text())["days"])
meas = sorted((v, k) for k, v in hl.items() if v is not None)
N["vRefillMeasured"] = ", ".join(f"{k} {v:.1f}\\,s" for v, k in meas)

# ---- Table: registered three-level replay, fresh days (3/6 min), plus 30 and 60 minutes
reg_order = ["TWAP", "AC kT=1", "AC kT=3", "AC kT=6", "MMM kT=3", "BRACE", "equal-budget BRACE", "BRACE + SNES",
             "W6 BRACE (CVaR-optimal prior)", "VWAP-trained BRACE", "adversarial BRACE (s0-4)"]
rows = []
for p in reg_order:
    r = lv(REG, p)
    cells = [NAMES[p], str(int(r.runs)), fm(r.mean_hs), f"{fm(r.cvar95_hs)} {ci(r.cvar_lo, r.cvar_hi)}"]
    for m in (30, 60):
        cells.append(fm(lv(W5[m], p).cvar95_hs) if (W5[m].policy == p).any() else "--")
    if p in ("MMM kT=3", "BRACE"):
        rows.append("\\addlinespace[2pt]")
    rows.append(" & ".join(cells) + " \\\\")
    k = key(p)
    N[f"vR{k}Mean"], N[f"vR{k}Cvar"], N[f"vR{k}CvarCI"] = fm(r.mean_hs), fm(r.cvar95_hs), ci(r.cvar_lo, r.cvar_hi)
    for m in (30, 60):
        if (W5[m].policy == p).any():
            N[f"vL{m}{k}Cvar".replace("30", "Thirty").replace("60", "Sixty")] = fm(lv(W5[m], p).cvar95_hs)
if V4:
    lvl = pd.DataFrame(V4["levels"])
    r = lvl[(lvl.condition == "fresh_sell_registered") & (lvl.row == "overlay")].iloc[0]
    rows.append("\\addlinespace[2pt]")
    rows.append(" & ".join(["MMM\\,+\\,SNES (overlay)", str(int(r.runs)), fm(r.mean_hs),
                            f"{fm(r.cvar95_hs)} {ci(r.cvar_lo, r.cvar_hi)}", "--", "--"]) + " \\\\")
(GEN / "tab_v3_reg.tex").write_text("\n".join(rows) + "\n")

# ---- Table: untouched 2025 days at 15 minutes (adversary, T9/T10)
rows = []
for p, lab in (("TWAP", "TWAP"), ("adversarial BRACE (s0-9)", "BRACE (adversary)"),
               ("no-adversary twin (s0-9)", "twin (no adversary)")):
    cells = [lab, "1" if p == "TWAP" else "10"]
    for s in ("sell", "buy"):
        r = lv(U15[s], p)
        cells += [fm(r.mean_hs), f"{fm(r.cvar95_hs)} {ci(r.cvar_lo, r.cvar_hi)}"]
    rows.append(" & ".join(cells) + " \\\\")
(GEN / "tab_v3_adv.tex").write_text("\n".join(rows) + "\n")
for t, s in (("T9_sell", "Sell"), ("T10_buy", "Buy")):
    N[f"vU{s}AdvCvar"], N[f"vU{s}TwinCvar"] = fm(T[t]["policy_cvar"]), fm(T[t]["comparator_cvar"])
    N[f"vU{s}AdvMean"], N[f"vU{s}TwinMean"] = fm(T[t]["policy_mean"]), fm(T[t]["comparator_mean"])
    N[f"vU{s}TwapCvar"] = fm(lv(U15[s.lower()], "TWAP").cvar95_hs)
    N[f"vU{s}P"] = fp(T[t]["p_holm"])
for t, s in (("T5_sell", "Sell"), ("T6_buy", "Buy")):
    N[f"vS{s}AdvCvar"], N[f"vS{s}TwinCvar"], N[f"vS{s}P"] = (fm(T[t]["policy_cvar"]), fm(T[t]["comparator_cvar"]),
                                                             fp(T[t]["p_holm"]))

# ---- Table: test-time adversary (T13)
G = pd.read_csv(OUT / "W2a_groups.csv")
att_order = [("TWAP", "TWAP"), ("AC kT=1", "AC $\\kappa T=1$"), ("AC kT=3", "AC $\\kappa T=3$"),
             ("AC kT=6", "AC $\\kappa T=6$"), ("MMM kT=3", "MMM $\\kappa T=3$"), ("BRACE (10)", "BRACE"),
             ("BRACE + SNES (5)", "\\snes{}"), ("W6 BRACE (10)", "BRACE, CVaR-optimal prior"),
             ("adversarial BRACE (10)", "BRACE (adversary)"), ("no-adversary twin (10)", "twin (no adversary)")]
rows = []
for g, lab in att_order:
    q = G[G.g == g].set_index("m")
    cells = [lab, f"{q.loc[1.0].clean_cvar95:.1f}"] + [f"{q.loc[m].adv_cvar95:,.1f}".replace(",", "{,}")
                                                       for m in (1.0, 2.0, 4.0)]
    if g == "BRACE (10)":
        rows.append("\\addlinespace[2pt]")
    rows.append(" & ".join(cells) + " \\\\")
(GEN / "tab_v3_attack.tex").write_text("\n".join(rows) + "\n")
for m in (1, 2, 4):
    t = T[f"T13_m{m}"]
    N[f"vAtt{WORDS[str(m)]}Adv"], N[f"vAtt{WORDS[str(m)]}Twin"] = (f"{t['adv_worst_cvar']:.1f}",
                                                                   f"{t['twin_worst_cvar']:,.1f}".replace(",", "{,}"))
    N[f"vAtt{WORDS[str(m)]}P"] = fp(t["p_holm"])
N["vAttSplits"] = f"{T['T13_m1']['splits']:,}".replace(",", "{,}")
sn = G[G.g == "BRACE + SNES (5)"].adv_cvar95
N["vAttSnesLo"], N["vAttSnesHi"] = f"{sn.min():.0f}", f"{sn.max():.0f}"
ad = G[G.g == "adversarial BRACE (10)"].adv_cvar95
N["vAttAdvLo"], N["vAttAdvHi"] = f"{ad.min():.0f}", f"{ad.max():.0f}"

# ---- T11 dose response, T14 equal budget, T7, T4/T12, T1-T3, T8, T15-T16
N["vDoseRho"], N["vDoseP"] = fm(T["T11"]["spearman_rho"]), fp(T["T11"]["p_one_sided"])
arms = T["T11"]["arms"]
N["vDoseZero"], N["vDoseFour"] = fm(arms["0.0"]["cvar95"]), fm(arms["4.0"]["cvar95"])
allseed = [c for a in arms.values() for c in a["cvar95_per_seed"] if a is not arms["0.0"]]
N["vDoseSeedLo"], N["vDoseSeedHi"] = fm(min(allseed), 1), fm(max(allseed), 1)
t14 = T["T14"]
N["vEqbSnes"], N["vEqbEqb"], N["vEqbP"] = fm(t14["policy_cvar"]), fm(t14["comparator_cvar"]), fp(t14["p_one_sided"])
lv14 = J("T14.json")["levels"]
for lab, k in (("equal-budget BRACE (215 it.)", "Eqb"), ("BRACE (20 it.)", "Base")):
    pr = lv14[lab]["cvar95_per_run"]
    N[f"vEqb{k}RunLo"], N[f"vEqb{k}RunHi"] = fm(min(pr)), fm(max(pr))
N["vSevenP"] = fp(T["T7"]["p_holm"])
N["vSevenBeyond"] = f"{T['T7']['resamples_beyond_frontier']:,}".replace(",", "{,}")
N["vFourBrace"], N["vFourTwap"] = fm(T["T4"]["cvar_policy"]), fm(T["T4"]["cvar_twap"])
N["vTwelveVwap"], N["vTwelveTwap"] = fm(T["T12"]["policy_cvar"]), fm(T["T12"]["comparator_cvar"])
N["vThreeBrace"], N["vThreeTwap"] = fm(T["T3"]["cvar_policy"]), fm(T["T3"]["cvar_twap"])
N["vThreeP"] = fp(T["T3"]["p_holm"])
sel = W1C["selection"]
N["vWOneCIter"], N["vWOneCValCvar"] = str(sel["iteration"]), fm(sel["val_cvar95"])
N["vWOneCValTwap"] = fm(sel["ac_val"]["val_cvar95"])
N["vWOneCSixteenP"] = fp(W1C["tests"]["T16"]["p_holm"])

# ---- levels of the confirmatory adaptivity test H_A (section 6.5): BRACE + SNES and its speed-matched clone, mean over
# the four draws and five seeds; must reproduce the stored paired difference of F3_results.json
K18 = Path("/wd/users/s24124/BRACE_v2/review_A13/out_k18")
def _c95(f):
    x = pd.read_parquet(f, columns=["is_hs"]).is_hs.to_numpy()
    k = int(-(-0.05 * len(x) // 1))
    return sorted(x)[-k:]
pol, clo = [], []
for s in ("rp_fresh", "rp_fresh2", "rp_fresh3", "rp_fresh4"):
    for i in range(5):
        base = K18 / "E5" / "rp_fresh" if s == "rp_fresh" else K18 / "F3" / s
        pol.append(sum(_c95(base / f"run:ppo_snes@qr_s{i}.parquet")) / len(_c95(base / f"run:ppo_snes@qr_s{i}.parquet")))
        cf = K18 / "F3" / s / f"cloneG:ppo_snes@qr_s{i}.parquet"
        clo.append(sum(_c95(cf)) / len(_c95(cf)))
ha_pol, ha_clo = sum(pol) / 20, sum(clo) / 20
stored = json.loads((K18 / "F3_results.json").read_text())["is_hs"]["H_A"]["cvar_policy_minus_cloneG"]
assert abs((ha_pol - ha_clo) - stored) < 5e-3, (ha_pol - ha_clo, stored)
N["vHaPol"], N["vHaClone"] = fm(ha_pol), fm(ha_clo)

# ---- Table: the test record
tests = [
    ("T1", "real ten-level book, $h=0$", "BRACE below TWAP", f"{N['vDBraceCvar']} vs {N['vDTwapCvar']}", T["T1"]),
    ("T2", "real ten-level book, $h=0$", "\\snes{} below TWAP", f"{N['vDSnesCvar']} vs {N['vDTwapCvar']}", T["T2"]),
    ("T3", "real ten-level book, $h=60$\\,s", "BRACE below TWAP", f"{N['vThreeBrace']} vs {N['vThreeTwap']}", T["T3"]),
    ("T4", "interval-VWAP benchmark", "BRACE below TWAP", f"{N['vFourBrace']} vs {N['vFourTwap']}", T["T4"]),
    ("T5", "2025 days, 3/6\\,min, sell", "adversary below twin", f"{N['vSSellAdvCvar']} vs {N['vSSellTwinCvar']}", T["T5_sell"]),
    ("T6", "2025 days, 3/6\\,min, buy", "adversary below twin", f"{N['vSBuyAdvCvar']} vs {N['vSBuyTwinCvar']}", T["T6_buy"]),
    ("T7", "fresh days", "CVaR-optimal prior below AC frontier", f"{fm(T['T7']['w6_cvar'])} (frontier test)", T["T7"]),
    ("T8", "real ten-level book, $h=0$", "CVaR-optimal prior below TWAP", f"{fm(T['T8']['policy_cvar'])} vs {N['vDTwapCvar']}", T["T8"]),
    ("T9", "2025 days, 15\\,min, sell", "adversary below twin", f"{N['vUSellAdvCvar']} vs {N['vUSellTwinCvar']}", T["T9_sell"]),
    ("T10", "2025 days, 15\\,min, buy", "adversary below twin", f"{N['vUBuyAdvCvar']} vs {N['vUBuyTwinCvar']}", T["T10_buy"]),
    ("T11", "fresh days, 5 budgets", "tail falls with adversary budget", f"$\\rho={N['vDoseRho']}$", T["T11"]),
    ("T12", "interval-VWAP benchmark", "VWAP-trained BRACE below TWAP", f"{N['vTwelveVwap']} vs {N['vTwelveTwap']}", T["T12"]),
    ("T13", "test-time adversary, $m=1,2,4$", "adversary below twin (worst case)",
     f"{N['vAttOneAdv']} vs {N['vAttOneTwin']} ($m=1$)", {"p_holm": max(T[f'T13_m{m}']['p_holm'] for m in (1, 2, 4)),
                                                          "supported": all(T[f'T13_m{m}']['supported'] for m in (1, 2, 4))}),
    ("T14", "fresh days", "\\snes{} below equal-budget BRACE", f"{N['vEqbSnes']} vs {N['vEqbEqb']}",
     {"p_holm": t14["p_one_sided"], "supported": t14["supported"]}),
    ("T15", "real ten-level book, $h=0$", "BRACE trained on it below TWAP",
     f"{fm(W1C['tests']['T15']['policy_cvar'])} vs {fm(W1C['tests']['T15']['comparator_cvar'])}", W1C["tests"]["T15"]),
    ("T16", "real ten-level book, $h=0$", "the same, below BRACE",
     f"{fm(W1C['tests']['T16']['policy_cvar'])} vs {fm(W1C['tests']['T16']['comparator_cvar'])}", W1C["tests"]["T16"]),
]
if V4:
    vt = V4["tests"]
    tests += [("T18", "fresh days, 3-level replay", "SNES overlay below MMM",
               f"{fm(vt['T18']['policy_cvar'])} vs {fm(vt['T18']['comparator_cvar'])}", vt["T18"]),
              ("T19", "2025 days, 3-level replay", "SNES overlay below MMM",
               f"{fm(vt['T19']['policy_cvar'])} vs {fm(vt['T19']['comparator_cvar'])}", vt["T19"]),
              ("T20", "real ten-level book, $h=0$", "SNES overlay below TWAP",
               f"{fm(vt['T20']['policy_cvar'])} vs {fm(vt['T20']['comparator_cvar'])}", vt["T20"])]
rows = []
for tid, data, claim, levels, t in tests:
    p = t.get("p_holm", t.get("p_one_sided"))
    out = "\\textbf{supported}" if t["supported"] else "not supported"
    rows.append(f"{tid.replace('T', 'V')} & {claim} & {data} & {levels} & {fp(p)} & {out} \\\\")
    if tid == "T16":
        rows.append("V17 & the same, below the validation-best AC & real ten-level book, $h=0$ & "
                    "validation chose TWAP: = V15 & -- & not supported \\\\")
(GEN / "tab_v3_tests.tex").write_text("\n".join(rows) + "\n")
nsup = sum(t["supported"] for *_, t in tests)
N["vTestsTotal"] = str(len(tests) + 1)               # + T17
N["vTestsSupported"] = str(nsup)

# ---- v4 overlays
if V4:
    vt = V4["tests"]
    for tid in ("T18", "T19", "T20"):
        k = {"T18": "Eighteen", "T19": "Nineteen", "T20": "Twenty"}[tid]
        N[f"v{k}Over"], N[f"v{k}Base"] = fm(vt[tid]["policy_cvar"]), fm(vt[tid]["comparator_cvar"])
        N[f"v{k}OverMean"], N[f"v{k}BaseMean"] = fm(vt[tid]["policy_mean"]), fm(vt[tid]["comparator_mean"])
        N[f"v{k}P"] = fp(vt[tid]["p_holm"])
        N[f"v{k}Days"] = str(vt[tid]["days"])
    selv = pd.read_csv(OUT / "V4/selection.csv")
    for arm, k in (("X-A", "A"), ("X-B", "B")):
        q = selv[selv.arm == arm]
        ch = [r[f"val_cvar_{int(r.chosen_episodes)}"] for _, r in q.iterrows()]
        N[f"vVal{k}Base"], N[f"vVal{k}Over"] = fm(q.val_cvar_0.mean()), fm(sum(ch) / len(ch))
        N[f"vVal{k}Better"] = str(sum(c < b0 for c, b0 in zip(ch, q.val_cvar_0)))
    N["vKeptA"], N["vKeptB"] = str(V4["kept_base_seeds"]["X-A"]), str(V4["kept_base_seeds"]["X-B"])
    lvl = pd.DataFrame(V4["levels"])
    labels = {"fresh_sell_registered": ("MMM", "fresh days, sell (V18)"), "u25_sell_registered": ("MMM", "2025 days, sell (V19)"),
              "fresh_buy_registered": ("MMM", "fresh days, buy"), "u25_buy_registered": ("MMM", "2025 days, buy"),
              "fresh_deep_h0_xa": ("MMM", "fresh days, real book $h=0$"),
              "fresh_deep_h0": ("TWAP", "fresh days, real book $h=0$ (V20)"),
              "fresh_deep_h10": ("TWAP", "real book, $h=10$\\,s"), "fresh_deep_h60": ("TWAP", "real book, $h=60$\\,s"),
              "fresh_deep_hinf": ("TWAP", "real book, $h=\\infty$")}
    rows = []
    for c, (base, lab) in labels.items():
        q = lvl[lvl.condition == c]
        if not len(q):
            continue
        b, o = q[q.row == "base"].iloc[0], q[q.row == "overlay"].iloc[0]
        if c == "fresh_deep_h0":
            rows.append("\\addlinespace[2pt]")
        rows.append(f"{base} & {lab} & {fm(b.mean_hs)} & {fm(b.cvar95_hs)} {ci(b.cvar_lo, b.cvar_hi)} & "
                    f"{fm(o.mean_hs)} & {fm(o.cvar95_hs)} {ci(o.cvar_lo, o.cvar_hi)} \\\\")
        k = key(c.replace("_", " "))
        N[f"vO{k}Base"], N[f"vO{k}Over"] = fm(b.cvar95_hs), fm(o.cvar95_hs)
        N[f"vO{k}BaseMean"], N[f"vO{k}OverMean"] = fm(b.mean_hs), fm(o.mean_hs)
    (GEN / "tab_v4.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ figure: where the policies lie (mean vs CVaR95)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
INK, MUTED = "#191919", "#666666"
# reference categorical palette, slots in fixed order (identity also given by marker shape and a direct label)
COL = {"BRACE": "#257de0", "BRACE + SNES": "#f47230", "adversarial BRACE (s0-4)": "#00b894",
       "W1c BRACE (trained on the deep book)": "#f2a600", "overlay": "#ee7fac"}
MK = {"BRACE": "o", "BRACE + SNES": "s", "adversarial BRACE (s0-4)": "^", "W1c BRACE (trained on the deep book)": "D",
      "overlay": "P"}
SHORT = {"BRACE": "BRACE", "BRACE + SNES": "BRACE+SNES", "adversarial BRACE (s0-4)": "BRACE (adversary)",
         "W1c BRACE (trained on the deep book)": "BRACE, real-book trained"}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
# label offsets (points) and alignment per panel, set by looking at the rendered figure
OFF = {0: {"TWAP": (4, 2, "left"), "AC 1": (4, -7, "left"), "AC 3": (0, -9, "center"), "AC 6": (0, 4, "center"),
           "MMM": (5, -3, "left"), "BRACE": (5, 2, "left"), "BRACE + SNES": (6, 3, "left"),
           "adversarial BRACE (s0-4)": (-5, -3, "right"), "overlay": (5, -7, "left")},
       1: {"TWAP": (0, 7, "center"), "AC 1": (4, -7, "left"), "AC 3": (4, -7, "left"), "AC 6": (4, -7, "left"),
           "MMM": (-5, 2, "right"), "BRACE": (5, -3, "left"), "BRACE + SNES": (5, -1, "left"),
           "adversarial BRACE (s0-4)": (-5, -3, "right"), "W1c BRACE (trained on the deep book)": (5, 2, "left"),
           "overlay": (5, -3, "left")}}


def label(ax, i, k, x, y, text, color):
    dx, dy, ha = OFF[i].get(k, (4, 2, "left"))
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=color, ha=ha,
                va="center")


panels = [(axs[0], REG, "(a) Fresh days, registered three-level replay", "fresh_sell_registered", "MMM+SNES"),
          (axs[1], L["h0"], "(b) Fresh days, real ten-level book ($h=0$)", None, None)]     # overlay: fig_v4_overlay
for i, (ax, df, title, v4c, v4lab) in enumerate(panels):
    ac = [lv(df, p) for p in ("TWAP", "AC kT=1", "AC kT=3", "AC kT=6")]
    ax.plot([r.mean_hs for r in ac], [r.cvar95_hs for r in ac], "-", color=MUTED, lw=1.0, zorder=1)
    ax.scatter([r.mean_hs for r in ac], [r.cvar95_hs for r in ac], s=14, color=MUTED, zorder=2, edgecolor="white",
               linewidth=0.8)
    for r, lab in zip(ac, ("TWAP", "AC 1", "AC 3", "AC 6")):
        label(ax, i, lab, r.mean_hs, r.cvar95_hs, lab, MUTED)
    m = lv(df, "MMM kT=3")
    ax.scatter([m.mean_hs], [m.cvar95_hs], marker="x", s=22, color=INK, zorder=3, linewidth=1.0)
    label(ax, i, "MMM", m.mean_hs, m.cvar95_hs, "MMM", INK)
    for p in COL:
        if p == "overlay" or not (df.policy == p).any():
            continue
        r = lv(df, p)
        ax.scatter([r.mean_hs], [r.cvar95_hs], marker=MK[p], s=30, color=COL[p], zorder=4, edgecolor="white",
                   linewidth=0.8)
        label(ax, i, p, r.mean_hs, r.cvar95_hs, SHORT[p], INK)
    if V4 and v4c:
        lvl = pd.DataFrame(V4["levels"])
        q = lvl[(lvl.condition == v4c) & (lvl.row == "overlay")]
        if len(q):
            r = q.iloc[0]
            ax.scatter([r.mean_hs], [r.cvar95_hs], marker=MK["overlay"], s=36, color=COL["overlay"], zorder=5,
                       edgecolor="white", linewidth=0.8)
            label(ax, i, "overlay", r.mean_hs, r.cvar95_hs, v4lab, INK)
    ax.margins(x=0.10, y=0.08)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Mean cost (hs)")
    ax.grid(color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
axs[0].set_ylabel("CVaR95 (hs)")
fig.tight_layout()
fig.savefig(FIG / "fig_v3_frontier.pdf")
plt.close(fig)

# ------------------------------------------------------------------ v4b: is the V20 gain real, and more than speed?
VB = J("V4B_results.json") if (OUT / "V4B_results.json").exists() else None
if VB:
    pr, sec = VB["primary"], VB["secondary_rp_fresh"]
    def g(res, k):
        return res["levels"][k]
    KTALL = ("0.25", "0.5", "0.75", "1", "1.5", "2", "3")
    grid = [k for k in pr["levels"] if k.startswith(("ac:", "acc:"))]
    best = min(["TWAP"] + grid, key=lambda k: pr["levels"][k]["cvar95"])
    def nice(k):
        if k == "TWAP":
            return "TWAP"
        kind, kt = k.split(":")
        return f"AC $\\kappa T={kt}$" + (" (continuous orders)" if kind == "acc" else "")
    for nm, k in (("Over", "TWAP + SNES"), ("Twap", "TWAP"), ("Clone", "speed-matched clones"), ("Sched", best)):
        N[f"vB{nm}Cvar"], N[f"vB{nm}Mean"] = fm(g(pr, k)["cvar95"]), fm(g(pr, k)["mean"])
        N[f"vB{nm}CvarCI"], N[f"vB{nm}MeanCI"] = ci(*g(pr, k)["cvar95_ci95"]), ci(*g(pr, k)["mean_ci95"])
        N[f"vBs{nm}Cvar"], N[f"vBs{nm}Mean"] = fm(g(sec, k)["cvar95"]), fm(g(sec, k)["mean"])
    N["vBSchedName"] = nice(best)
    for t, w in (("R1", "One"), ("R2", "Two"), ("R3", "Three")):
        N[f"vB{w}P"], N[f"vBs{w}P"] = fp(pr["tests"][t]["p_holm"]), fp(sec["tests"][t]["p_one_sided"])
    N["vBMeanP"], N["vBOrders"] = fp(pr["mean_vs_twap"]["p_one_sided"]), f"{pr['orders']:,}".replace(",", "{,}")
    act = [i for i, c in enumerate(json.loads(pd.DataFrame(V4["levels"]).query(
        "condition == 'fresh_deep_h0' and row == 'overlay'").iloc[0].cvar95_per_run)) if abs(c - V4["tests"]["T20"]["comparator_cvar"]) > 1e-3]
    tw, po, pc = g(pr, "TWAP")["cvar95"], pr["per_seed_cvar95"]["over"], pr["per_seed_cvar95"]["clone"]
    N["vBActive"] = str(len(act))
    N["vBActiveBelowTwap"] = str(sum(po[i] < tw for i in act))
    N["vBActiveBelowClone"] = str(sum(po[i] < pc[i] for i in act))
    N["vBDrawsBelow"] = str(sum(d["levels"]["TWAP + SNES"]["cvar95"] < d["levels"]["TWAP"]["cvar95"] for d in VB["per_draw"].values()))
    # what the correction does (descriptive): the orders whose path or order type differs from TWAP, three new draws
    import numpy as np
    V3ROOT = OUT.parent
    share, ct, co, nl, nm, da, wt, imp, off = [], [], [], [], [], [], [], [], []
    per = {i: [0, 0] for i in act}
    for dr in pr["draws"]:
        dd = OUT / "V4B" / dr
        tw_ = pd.read_parquet(dd / "run:twap@qrr_s0.parquet", columns=["is_hs", "hold", "n_lim", "n_mo"])
        h0 = np.stack(tw_["hold"].values)
        for i in act:
            f = pd.read_parquet(dd / f"trun:ov_twap_snes_s{i}.parquet", columns=["is_hs", "hold", "n_lim", "n_mo"])
            h = np.stack(f["hold"].values)
            ch = (np.abs(h - h0) > 1e-3).any(1) | (f.n_lim != tw_.n_lim).to_numpy()
            per[i][0] += int(ch.sum()); per[i][1] += len(f)
            ct.append(tw_.is_hs[ch].sum()); co.append(f.is_hs[ch].sum()); nl.append(f.n_lim[ch].sum()); nm.append(f.n_mo[ch].sum())
            wt.append(int(ch.sum())); off.append(np.abs(h.mean(0) - h0.mean(0)).max())
    sh = [100 * a_ / b_ for a_, b_ in per.values()]
    N["vBChgLo"], N["vBChgHi"] = fm(min(sh), 1), fm(max(sh), 1)
    N["vBChgTwap"], N["vBChgOver"] = fm(sum(ct) / sum(wt), 1), fm(sum(co) / sum(wt), 1)
    N["vBChgLim"], N["vBChgMo"] = fm(sum(nl) / sum(wt), 1), fm(sum(nm) / sum(wt), 1)
    N["vBPathOff"] = fm(100 * max(off), 1)
    # frontier regret on the fresh days (post hoc) and the new-days test (v4c), as levels: mean cost of the overlay and of
    # the AC frontier at the overlay's own CVaR95
    FP = J("V4B_frontier_posthoc.json")["all_four_draws"]
    for w, k in (("Fp", "over|both"), ("FpC", "clone|both")):
        q = FP[k]
        N[f"v{w}Mean"], N[f"v{w}Front"], N[f"v{w}Cvar"] = fm(q["mean"]), fm(q["frontier_mean"]), fm(q["cvar95"])
        N[f"v{w}D"], N[f"v{w}CI"], N[f"v{w}P"] = fm(q["D"], 3), ci(*q["ci95"], 3), fp(q["p_one_sided"])
    VC = J("V4C_results.json") if (OUT / "V4C_results.json").exists() else None
    if VC:
        pc_ = VC["primary"]
        bestc = min(["TWAP"] + grid, key=lambda k: g(pc_, k)["cvar95"])
        for nm, k in (("Over", "TWAP + SNES"), ("Twap", "TWAP"), ("Clone", "speed-matched clones"), ("Sched", bestc)):
            N[f"vC{nm}Cvar"], N[f"vC{nm}Mean"], N[f"vC{nm}CvarCI"] = fm(g(pc_, k)["cvar95"]), fm(g(pc_, k)["mean"]), ci(*g(pc_, k)["cvar95_ci95"])
        N["vCSchedName"] = nice(bestc)
        for t, w in (("S1", "One"), ("S2", "Two"), ("S3", "Three")):
            N[f"vC{w}P"] = fp(pc_["tests"][t]["p_holm"])
        q = pc_["tests"]["S1"]
        N["vCD"], N["vCDCI"], N["vCFront"] = fm(q["D"], 3), ci(*q["ci95"], 3), fm(q["frontier_mean"])
        q = pc_["frontier"]["clone|both"]
        N["vCCloneD"] = fm(q["D"], 3)
        N["vCDays"], N["vCOrders"] = str(pc_["days"]), f"{pc_['orders']:,}".replace(",", "{,}")
        twc, oc = g(pc_, "TWAP")["cvar95"], pc_["per_seed_cvar95"]["over"]
        N["vCActiveBelowTwap"] = str(sum(oc[i] < twc for i in act))
        N["vCDrawsBelow"] = str(sum(d["levels"]["TWAP + SNES"]["cvar95"] < d["levels"]["TWAP"]["cvar95"] for d in VC["per_draw"].values()))
        # where the 2025 gain comes from (descriptive): share of the summed gain from the 20 orders with the largest gains,
        # and the days on which the summed gain is positive, per draw and corrected seed
        top, dpos, dneg, chs = [], [], [], []
        for dr in pc_["draws"]:
            dd = OUT / "V4C" / dr
            with np.load(V3ROOT / "roots/u25_v3/results/replay_windows" / f"{dr}_4096.npz") as z:
                day = z["meta"][:, 0].astype(int)
            tw_ = pd.read_parquet(dd / "run:twap@qrr_s0.parquet", columns=["is_hs", "hold", "n_lim"])
            h0 = np.stack(tw_["hold"].values)
            for i in act:
                f = pd.read_parquet(dd / f"trun:ov_twap_snes_s{i}.parquet", columns=["is_hs", "hold", "n_lim"])
                gain = (tw_.is_hs - f.is_hs).to_numpy()
                top.append(100 * np.sort(gain)[-20:].sum() / gain.sum())
                gd = pd.Series(gain).groupby(day).sum()
                dpos.append(int((gd > 1e-9).sum())); dneg.append(int((gd < -1e-9).sum()))
                h = np.stack(f["hold"].values)
                chs.append(100 * ((np.abs(h - h0) > 1e-3).any(1) | (f.n_lim != tw_.n_lim).to_numpy()).mean())
        N["vCTopLo"], N["vCTopHi"] = f"{min(top):.0f}", f"{max(top):.0f}"
        N["vCDaysLo"], N["vCDaysHi"] = str(min(dpos)), str(max(dpos))
        N["vCNegLo"], N["vCNegHi"] = str(min(dneg)), str(max(dneg))
        N["vCMoreDays"] = str(sum(a_ > b_ for a_, b_ in zip(dpos, dneg))); N["vCRuns"] = str(len(dpos))
        N["vCChgLo"], N["vCChgHi"] = fm(min(chs), 1), fm(max(chs), 1)
        FL = OUT / "V4C_flags/rp_u25/h0"                        # descriptive: market orders beyond the ten recorded levels
        if FL.exists():
            tf = pd.read_parquet(FL / "run:twap@qrr_s0.parquet", columns=["is_hs", "beyond_real"])
            k = int(np.ceil(0.05 * len(tf)))
            N["vFlagTwapTail"] = f"{100 * tf.beyond_real.to_numpy()[np.argsort(tf.is_hs.to_numpy())[-k:]].mean():.1f}"
            N["vFlagTwapAll"] = f"{100 * tf.beyond_real.mean():.0f}"
            tops = []
            for fn in sorted(FL.glob("trun:ov_twap_snes_s*.parquet")):
                fo = pd.read_parquet(fn, columns=["is_hs"])
                tops.append(tf.beyond_real.to_numpy()[np.argsort((tf.is_hs - fo.is_hs).to_numpy())[-20:]].mean())
            N["vFlagTopAll"] = "all" if min(tops) == 1 else f"{100 * min(tops):.0f}\\%"
            N["vFlagSeeds"] = str(len(tops))
        sec = pc_                                              # the table's right block: the 2025 days
    rows = []
    shown = ["TWAP"] + [f"{a}:{t}" for a in ("ac", "acc") for t in KTALL if t in ("0.5", "1", "2", "3") or f"{a}:{t}" == best]
    for k in shown + ["speed-matched clones", "TWAP + SNES"]:
        lab = {"speed-matched clones": "speed-matched clones of the overlay", "TWAP + SNES": "\\textbf{TWAP\\,+\\,SNES}"}.get(k) or nice(k)
        if k == "speed-matched clones" or k in (next(x for x in shown if x.startswith("ac:")),
                                                next(x for x in shown if x.startswith("acc:"))):
            rows.append("\\addlinespace[2pt]")
        rows.append(" & ".join([lab, str(g(pr, k)["runs"]), fm(g(pr, k)["mean"]), f"{fm(g(pr, k)['cvar95'])} {ci(*g(pr, k)['cvar95_ci95'])}",
                                fm(g(sec, k)["mean"]), fm(g(sec, k)["cvar95"]) + (f" {ci(*g(sec, k)['cvar95_ci95'])}" if VC else "")]) + " \\\\")
    (GEN / "tab_v4b.tex").write_text("\n".join(rows) + "\n")

    def zoom(ax, res, title, legend):
        for kind, ls, lab in (("ac", "-", "AC, grid orders"), ("acc", "--", "AC, continuous orders")):
            pts = [g(res, "TWAP")] + [g(res, f"{kind}:{t}") for t in ("0.25", "0.5", "0.75", "1", "1.5")]
            ax.plot([q["mean"] for q in pts], [q["cvar95"] for q in pts], ls, marker="o", ms=3, color=MUTED, lw=1.0, label=lab, zorder=2)
        ax.scatter(g(res, "TWAP")["mean"], g(res, "TWAP")["cvar95"], s=58, color=INK, zorder=3, label="TWAP", marker="s")
        ax.scatter(g(res, "speed-matched clones")["mean"], g(res, "speed-matched clones")["cvar95"], s=16, marker="D",
                   color=COL["BRACE"], zorder=5, edgecolor="white", linewidth=0.6, label="speed-matched clones (average)")
        m_, c_ = res["per_seed_mean"]["over"], res["per_seed_cvar95"]["over"]
        ax.scatter([m_[i] for i in act], [c_[i] for i in act], s=12, color=COL["overlay"], zorder=4, label=f"TWAP+SNES, the {len(act)} corrected seeds")
        ax.scatter(g(res, "TWAP + SNES")["mean"], g(res, "TWAP + SNES")["cvar95"], s=52, marker="P", color=COL["overlay"], zorder=6,
                   edgecolor=INK, linewidth=0.6, label="TWAP+SNES (average of all 10)")
        ax.set_xlabel("Mean cost (hs)"); ax.set_title(title, loc="left"); ax.margins(x=0.07, y=0.09)
        ax.grid(color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    if VC:
        fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
        zoom(axs[0], pr, f"(a) {pr['days']} fresh days of 2026", False)
        zoom(axs[1], VC["primary"], f"(b) {VC['primary']['days']} days of 2025", False)
        axs[0].set_ylabel("CVaR95 (hs)")
        h_, l_ = axs[0].get_legend_handles_labels()
        fig.legend(h_, l_, frameon=False, fontsize=6.3, ncol=3, loc="lower center")
        fig.tight_layout(rect=(0, 0.11, 1, 1))
    else:
        fig, ax = plt.subplots(figsize=(4.2, 3.0)); zoom(ax, pr, "Fresh days, real ten-level book", True)
        ax.set_ylabel("CVaR95 (hs)"); ax.legend(frameon=False, fontsize=6); fig.tight_layout()
    fig.savefig(FIG / "fig_v4_overlay.pdf"); plt.close(fig)

# ------------------------------------------------------------------ v4d: stress tests of the 2025 result (P1-P6)
VE = J("V4E_results.json") if (OUT / "V4E_results.json").exists() else None
if VE and "tests" in VE:
    SET = {"flat": "Flat", "thin": "Thin", "thick": "Thick", "h10": "Hten", "h60": "Hsixty", "hinf": "Hinf", "buy": "Buy"}

    def nice_s(k):
        if k == "run:twap@qrr_s0" or k == "TWAP":
            return "TWAP"
        kind, kt = k.split(":")
        return f"AC $\\kappa T={kt}$" + (", cont." if kind == "acc" else "")

    def e_row(res):
        lv_, fr = res["levels"], res["frontier"]["over"]
        bs = res["best_schedule_by_cvar"]
        return {"twm": lv_["TWAP"]["mean"], "twc": lv_["TWAP"]["cvar95"], "bsc": bs["cvar95"], "bsm": bs["mean"],
                "bsn": nice_s(bs["name"]), "om": lv_["TWAP + SNES"]["mean"], "oc": lv_["TWAP + SNES"]["cvar95"],
                "oci": lv_["TWAP + SNES"]["cvar95_ci95"], "cc": lv_["speed-matched clones"]["cvar95"],
                "D": fr["D"], "Dci": fr["ci95"], "unr": fr["share_unreachable"]}
    for st, w in SET.items():
        r = e_row(VE["settings"][st]["u25"])
        N[f"vE{w}TwapMean"], N[f"vE{w}TwapCvar"] = fm(r["twm"]), fm(r["twc"])
        N[f"vE{w}OverMean"], N[f"vE{w}OverCvar"], N[f"vE{w}OverCvarCI"] = fm(r["om"]), fm(r["oc"]), ci(*r["oci"])
        N[f"vE{w}SchedCvar"], N[f"vE{w}SchedMean"], N[f"vE{w}SchedName"] = fm(r["bsc"]), fm(r["bsm"]), r["bsn"]
        N[f"vE{w}CloneCvar"], N[f"vE{w}D"], N[f"vE{w}DCI"] = fm(r["cc"]), fm(r["D"], 3), ci(*r["Dci"], 3)
        if "fresh" in VE["settings"][st]:
            f_ = e_row(VE["settings"][st]["fresh"])
            N[f"vEFr{w}TwapCvar"], N[f"vEFr{w}OverCvar"], N[f"vEFr{w}SchedCvar"] = fm(f_["twc"]), fm(f_["oc"]), fm(f_["bsc"])
            N[f"vEFr{w}TwapMean"], N[f"vEFr{w}OverMean"], N[f"vEFr{w}D"] = fm(f_["twm"]), fm(f_["om"]), fm(f_["D"], 3)
            N[f"vEFr{w}DCI"] = ci(*f_["Dci"], 3)
        bc = VE["settings"][st]["u25"]["beyond_counts"]
        N[f"vE{w}BeyondTwap"] = f"{100 * bc['TWAP']['beyond_record_share']:.1f}"
    # per draw, per seed, clones, lowest tail, beyond-record shares (all settings)
    nD = nC = nPairs = 0; exc = []
    for st in VE["settings"]:
        for dr, x in VE["settings"][st]["per_draw"].items():
            nPairs += 1
            nD += x["frontier"]["over"]["ci95"][1] < 0
            if x["vs"]["twap"]["ci95"][1] < 0:
                nC += 1
            else:
                exc.append((st, dr, x["vs"]["twap"]["policy_cvar"], x["vs"]["twap"]["comparator_cvar"]))
    N["vEPairs"], N["vEPairsD"], N["vEPairsC"] = str(nPairs), str(nD), str(nC)
    assert len(exc) == 1 and exc[0][:2] == ("buy", "rp_fresh4"), exc
    N["vEExcOver"], N["vEExcTwap"] = fm(exc[0][2]), fm(exc[0][3])
    parts = [VE["settings"][st][pt] for st in VE["settings"] for pt in ("u25", "fresh") if pt in VE["settings"][st]]
    allbelow = True
    for a in parts:
        tw = a["levels"]["TWAP"]
        for i in range(10):
            if i in a["corrected_seeds_first_draw"]:
                allbelow &= a["per_seed_cvar95"][i] < tw["cvar95"] and a["per_seed_mean"][i] < tw["mean"]
            else:
                allbelow &= abs(a["per_seed_cvar95"][i] - tw["cvar95"]) < 1e-9
    assert allbelow and all(len(a["corrected_seeds_first_draw"]) == 7 for a in parts)
    N["vENParts"] = str(len(parts))
    cl = {st: VE["settings"][st]["u25"]["frontier"]["clone"] for st in VE["settings"]}
    other = [cl[st]["D"] for st in cl if st not in ("h60", "hinf")] + [cl[st]["D"] for st in ("flat", "buy") if False]
    N["vECloneDLo"], N["vECloneDHi"] = fm(min(other), 3), fm(max(other), 3)
    N["vECloneDHsixty"], N["vECloneDHsixtyCI"] = fm(cl["h60"]["D"], 3), ci(*cl["h60"]["ci95"], 3)
    N["vECloneDHinf"], N["vECloneDHinfCI"] = fm(cl["hinf"]["D"], 3), ci(*cl["hinf"]["ci95"], 3)
    low = [st for st in VE["settings"] if VE["settings"][st]["u25"]["levels"]["TWAP + SNES"]["cvar95"]
           < VE["settings"][st]["u25"]["best_schedule_by_cvar"]["cvar95"]]
    assert sorted(low) == sorted(set(SET) - {"flat"}), low
    N["vELowestN"] = str(len(low))
    N["vEFlatUnr"] = fm(100 * (1 - VE["settings"]["flat"]["u25"]["frontier"]["over"]["share_unreachable"]), 0)
    for st in ("flat", "buy"):
        f_ = e_row(VE["settings"][st]["fresh"])
        N[f"vEFr{SET[st]}SchedMean"], N[f"vEFr{SET[st]}SchedName"] = fm(f_["bsm"]), f_["bsn"]
        N[f"vEFr{SET[st]}BeyondTwap"] = f"{100 * VE['settings'][st]['fresh']['beyond_counts']['TWAP']['beyond_record_share']:.1f}"
    N["vEFrOrders"] = f"{VE['settings']['flat']['fresh']['orders']:,}".replace(",", "{,}")
    N["vEFrDays"] = str(VE["settings"]["flat"]["fresh"]["days"])
    T = VE["tests"]
    for t, w in (("P1", "One"), ("P2", "Two"), ("P3", "Three"), ("P4", "Four"), ("P5", "Five"), ("P6", "Six")):
        N[f"vEP{w}P"] = fp(T[t]["p_holm"])
        N[f"vEP{w}Res"] = "supported" if T[t]["supported"] else "not supported"
    N["vENSupported"] = str(sum(T[t]["supported"] for t in T))
    N["vEPMax"] = fp(max(T[t]["p_holm"] for t in T))
    gp = VE["gates"]["G_path"]
    _m, _e = f"{max(v['open_loop_max_abs'] for v in gp.values()):.1e}".split("e")
    N["vEPathMax"] = f"${_m}\\times10^{{{int(_e)}}}$"
    ch = [s for v in gp.values() for s in v["closed_loop_share_changed"].values()]
    N["vEChgLo"], N["vEChgHi"] = fm(100 * min(ch), 1), fm(100 * max(ch), 1)
    # table: one row per setting, 2025 days (tests marked), then the fresh days (descriptive)
    ref = VC["primary"] if VC else None
    rows = []

    def kt_short(name):                 # "AC $\\kappa T=1.5$, cont." -> "1.5c"
        kt = name.split("=")[1].split("$")[0]
        return kt + ("c" if "cont." in name else "")

    def trow(label, r, test=""):
        return " & ".join([label, fm(r["twm"]), fm(r["twc"]), fm(r["bsc"]), kt_short(r["bsn"]), fm(r["om"]),
                           f"{fm(r['oc'])} {ci(*r['oci'])}", f"{fm(r['D'], 2)} {ci(*r['Dci'], 2)}", test]) + " \\\\"
    rows.append("\\multicolumn{9}{@{}l}{\\emph{Days of 2025, selling unless stated (3 draws, %s orders)}} \\\\" % N["vCOrders"])
    if ref:
        rr = {"twm": ref["levels"]["TWAP"]["mean"], "twc": ref["levels"]["TWAP"]["cvar95"],
              "bsc": min(ref["levels"][k]["cvar95"] for k in ref["levels"] if k.startswith(("ac:", "acc:"))),
              "om": ref["levels"]["TWAP + SNES"]["mean"], "oc": ref["levels"]["TWAP + SNES"]["cvar95"],
              "oci": ref["levels"]["TWAP + SNES"]["cvar95_ci95"], "D": ref["tests"]["S1"]["D"], "Dci": ref["tests"]["S1"]["ci95"]}
        rr["bsc"] = min(rr["bsc"], rr["twc"])
        rr["bsn"] = N["vCSchedName"].replace(" (continuous orders)", ", cont.")
        rows.append(trow("Extrapolated (S1--S3)", rr, "S1, S2"))
    lab = {"flat": "Flat", "thick": "Thick ($2\\times$)", "thin": "Thin ($0.5\\times$)",
           "h10": "$h=10$\\,s", "h60": "$h=60$\\,s", "hinf": "$h=\\infty$", "buy": "Buying"}
    tst = {"flat": ("P1", "P2"), "h60": ("P3", "P4"), "buy": ("P5", "P6")}
    for st in ("flat", "thick", "thin", "h10", "h60", "hinf", "buy"):
        t = tst.get(st)
        cell = f"{t[0]}, {t[1]}" if t else "--"
        if st in ("thick", "h10", "buy"):
            rows.append("\\addlinespace[2pt]")
        rows.append(trow(lab[st], e_row(VE["settings"][st]["u25"]), cell))
    rows.append("\\addlinespace[3pt]")
    rows.append("\\multicolumn{9}{@{}l}{\\emph{Fresh days of 2026 (4 draws, %s orders), descriptive}} \\\\" % N["vEFrOrders"])
    for st in ("flat", "buy"):
        rows.append(trow(lab[st], e_row(VE["settings"][st]["fresh"]), "--"))
    (GEN / "tab_v4e.tex").write_text("\n".join(rows) + "\n")

with open(GEN / "numbers_v3.tex", "w") as fh:
    fh.write("% Generated by supplementary/make_assets_v3.py from brace_v3/out. Do not edit.\n")
    for k, v in sorted(N.items()):
        name = "".join(WORDS.get(ch, ch) for ch in k)
        assert name.isalpha(), k
        fh.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")
print(f"{len(N)} follow-up numbers, tables and fig_v3_frontier.pdf written (v4 {'included' if V4 else 'pending'})")
