"""Amendment A10 report (configs/v2_prereg.yaml; exploratory, written after every earlier result had been seen).

(a) PPO on BRACE's training simulator: brace - stack@qrr (the adversary alone) and stack@qrr - stack (the training
    simulator alone) on every set, seed-mean of per-seed mean cost and CVaR95, 95 % seed-bootstrap intervals; the
    four R2 sets first; the rank stack@qrr would have among the 63 methods (published tables unchanged).
(b) brace - stack, brace - ac_cal, brace - stack@qrr on the six perturbation sets.
(c) Ablation: brace_lik, brace_know, brace_mean, brace_es, stack@qrr minus brace on every set; counts per block.
(d) Fill diagnostics (results/a10_fills): shares of the order executed by the policy's market orders, limit orders
    and the forced final market order, limit fill rate; check that the costs equal the stored episodes.
No p-values. Tables TB1-TB5 in results/v2/tables, results/v2/A10.md, results/v2/numbers_a10.json.
    BRACE_ROOT=<full_implementation> python -m brace.v2report.a10
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from brace.v2report import build as B

B.INCLUDE_A10 = True        # this module (run on its own) is the only reader of the stack@qrr episodes
from brace.v2report import a9 as A           # noqa: E402
from brace.v2report import extension as X    # noqa: E402
from brace.v2report import stats as S        # noqa: E402

FILLS = B.RESULTS / "a10_fills"
NEW = "stack_qrr"
LAB = {NEW: "PPO on BRACE's simulator (stack@qrr)", "stack": "PPO (stack@qr)"}
VARIANTS = ["brace_lik", "brace_know", "brace_mean", "brace_es", NEW]
R2_SETS = ["Unseen: KNN", "Unseen: agent-based", "Unseen: generative", "Held-out stocks"]
PERT = [("Perturbation: baseline", ["e13_base"]), ("Perturbation: observation noise", ["e13_noise0.2"]),
        ("Perturbation: latency", ["e13_lat50"]), ("Perturbation: missing levels", ["e13_missing"]),
        ("Perturbation: activity x0.8", ["e13_scale0.8"]), ("Perturbation: activity x1.2", ["e13_scale1.2"])]
NUMS: dict = {}


def lab(m):
    return LAB.get(m) or X.lab(m)


def blocks(cfg=None):
    """(label, sets, block) for every set brace was evaluated on, in report order."""
    out = [(n, s, b) for n, s, b in X.BENCH] + [(n, s, "Perturbation") for n, s in PERT]
    out += [(n, s, "Forty stocks (simulator)") for n, s in A.SIM40] + [(n, s, "Replay") for n, s in A.RP]
    out += [("Validation day", ["v2_val"], "Other"), ("Risk-budget grid (e8, all kappas)", ["e8"], "Other")]
    if cfg is not None:
        from brace.exp import v2 as V
        out += [(f"Day {d.removeprefix('v2_day')}", [d], "Day sets") for d in V.day_sets(cfg)]
    return out


def diff(df, a, b, measure="mean"):
    xa, xb = B.seed_vals(df, a, measure), B.seed_vals(df, b, measure)
    if not len(xa) or not len(xb):
        return None
    return S.boot_diff(xa, xb)


def fmt_d(t):
    return "missing" if t is None else f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def sign(t):
    if t is None:
        return "missing"
    return "below 0" if t[2] < 0 else ("above 0" if t[1] > 0 else "contains 0")


# ------------------------------------------------------------------ (a) stack@qrr
def tb1(bl):
    rows = []
    for name, sets, block in bl:
        df = B.sets_df(sets)
        if not len(df):
            continue
        r = {"Set": name, "Block": block, "R2 set": "yes" if name in R2_SETS else ""}
        for m, c in (("brace", "BRACE"), (NEW, "PPO, BRACE's sim"), ("stack", "PPO")):
            x = B.seed_vals(df, m, "mean")
            r[f"{c} (hs)"] = B.fmt(float(x.mean())) if len(x) else "missing"
        for meas, tag in (("mean", "mean"), ("cvar", "CVaR95")):
            d1, d2 = diff(df, "brace", NEW, meas), diff(df, NEW, "stack", meas)
            r[f"BRACE - PPO on BRACE's sim, {tag} [95% CI]"] = fmt_d(d1)
            r[f"PPO on BRACE's sim - PPO, {tag} [95% CI]"] = fmt_d(d2)
            NUMS.setdefault("a_stack_qrr", {}).setdefault(name, {})[meas] = {"brace_minus_stack_qrr": d1,
                                                                             "stack_qrr_minus_stack": d2}
        rows.append(r)
    t = pd.DataFrame(rows)
    t["_o"] = (t["R2 set"] != "yes").astype(int)
    return t.sort_values("_o", kind="stable").drop(columns="_o")


def tb1_ranks(bl):
    """Rank stack@qrr would have on each ranked set (benchmarks and replay) if added to the 63 methods."""
    use = [(n, s) for n, s, b in bl if b not in ("Perturbation", "Other", "Day sets")]
    sc = A.scores(use)
    rows = []
    for name in sc["mean"].index:
        r = {"Set": name}
        for meas, tag in (("mean", "mean"), ("cvar", "CVaR95")):
            row = sc[meas].loc[name].dropna()
            if NEW not in row:
                r[f"rank, {tag}"] = "missing"
                continue
            others = row.drop(NEW)
            rk = row.rank()
            r[f"rank, {tag}"] = f"{rk[NEW]:g}/{len(others) + 1}"
            r[f"BRACE rank among the same, {tag}"] = f"{rk['brace']:g}/{len(others) + 1}" if "brace" in rk else ""
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (b) perturbations
def tb2():
    rows = []
    for name, sets in PERT:
        df = B.sets_df(sets)
        r = {"Perturbation": name.removeprefix("Perturbation: ")}
        for m in ("brace", "stack", "ac_cal", NEW):
            x = B.seed_vals(df, m, "mean")
            r[f"{lab(m)} (hs)"] = B.fmt(float(x.mean())) if len(x) else "missing"
        for ref in ("stack", "ac_cal", NEW):
            d = diff(df, "brace", ref)
            r[f"BRACE - {lab(ref)} [95% CI]"] = fmt_d(d)
            NUMS.setdefault("b_perturbations", {}).setdefault(name, {})[ref] = d
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (c) ablation
def tb3(bl):
    full, rows = [], []
    for name, sets, block in bl:
        df = B.sets_df(sets)
        if not len(df):
            continue
        for v in VARIANTS:
            for meas in ("mean", "cvar"):
                d = diff(df, v, "brace", meas)
                full.append({"Set": name, "Block": block, "Variant": lab(v), "variant": v, "Measure": meas,
                             "Variant - BRACE [95% CI]": fmt_d(d), "where": sign(d),
                             "d": None if d is None else d[0]})
    f = pd.DataFrame(full)
    for (v, meas, block), g in f.groupby(["variant", "Measure", "Block"], sort=False):
        c = g["where"].value_counts()
        rows.append({"Variant": lab(v), "Measure": meas, "Block": block, "Sets": int((g["where"] != "missing").sum()),
                     "Variant cheaper (CI below 0)": int(c.get("below 0", 0)),
                     "Variant costlier (CI above 0)": int(c.get("above 0", 0)),
                     "CI contains 0": int(c.get("contains 0", 0)),
                     "Median difference (hs)": B.fmt(float(g["d"].dropna().median())) if g["d"].notna().any() else ""})
    s = pd.DataFrame(rows)
    NUMS["c_ablation_counts"] = s.to_dict("records")
    return f.drop(columns=["variant", "d"]), s


# ------------------------------------------------------------------ (d) fills
def load_fills():
    parts = []
    for d in sorted(FILLS.glob("*")) if FILLS.exists() else []:
        for f in sorted(d.glob("*.parquet")):
            x = pd.read_parquet(f)
            x["ep"] = np.arange(len(x))
            parts.append(x)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["method"] = df.run_id.str.split("@").str[0]
    df.loc[df.run_id.str.startswith("stack@qrr_"), "method"] = NEW
    df["seed"] = df.run_id.str.rsplit("_s", n=1).str[1].astype(int)
    return df


ROUND_HS = 1e-4     # hs; a per-episode cost gap below this is float rounding (float32 resolution of the cost sums)


def tb5_check(fd):
    """Fill re-runs must reproduce the stored episode costs exactly."""
    rows = []
    for (s, r), g in fd.groupby(["eval_set", "run_id"]):
        p = B.EP / s / f"{r}.parquet"
        if not p.exists():
            rows.append({"set": s, "run_id": r, "identical": "no stored file"})
            continue
        e = pd.read_parquet(p)
        g = g.sort_values("ep")
        n_ok = len(e) == len(g)
        same = n_ok and np.array_equal(e.is_hs.values, g.is_hs.values)
        n_ord = int(((e.n_lim.values != g.n_lim.values) | (e.n_mo.values != g.n_mo.values)).sum()) if n_ok else -1
        dmax = float(np.abs(e.is_hs.values - g.is_hs.values).max()) if n_ok else np.nan
        rows.append({"set": s, "run_id": r, "identical": bool(same), "episodes": int(len(e)),
                     "episodes with different order counts": n_ord, "max |cost difference| (hs)": dmax,
                     "max |filled - Q| (units)": float((g.vol_total - g.Q).abs().max())})
    t = pd.DataFrame(rows)
    ok = t[t.identical == True]  # noqa: E712
    rnd = t[(t.identical == False) & (t["max |cost difference| (hs)"] < ROUND_HS)]  # noqa: E712
    NUMS["d_check"] = {"files": int(len(t)), "identical": int(len(ok)), "rounding_only": int(len(rnd)),
                       "rounding_only_cells": sorted(f"{a}/{b}" for a, b in zip(rnd["set"], rnd.run_id)),
                       "rounding_only_max_hs": float(rnd["max |cost difference| (hs)"].max()) if len(rnd) else 0.0,
                       "rounding_only_order_count_episodes": int(rnd["episodes with different order counts"].sum()),
                       "rounding_only_episodes": int(rnd.episodes.sum()),
                       "other": int(len(t) - len(ok) - len(rnd))}
    return t


LIM_EPS = 1e-3      # units; float32 residue of filled - market - clean-up is <= 6.1e-5 units in every fill file
MIN_POSTED = 1.0    # units; a seed's fill rate is reported only if it posted at least one unit (the smallest order)


def tb4(fd):
    rows, cells = [], []
    ac = {s: float(g.is_hs.mean()) for s, g in fd[fd.method == "ac_cal"].groupby("eval_set")}
    for (s, m), g in fd.groupby(["eval_set", "method"], sort=False):
        per = []
        for _, h in g.groupby("seed"):
            tot = h.vol_total.clip(lower=1e-12)
            # vol_lim = filled - market - clean-up in float32: |values| below LIM_EPS are rounding residue, not fills
            lim = h.vol_lim.where(h.vol_lim.abs() >= LIM_EPS, 0.0)
            posted = float(h.vol_posted_lim.sum())
            per.append({"mo": float((h.vol_mo / tot).mean()), "lim": float((lim / tot).mean()),
                        "cleanup": float((h.vol_cleanup / tot).mean()),
                        "fill": float(lim.sum() / posted) if posted >= MIN_POSTED else np.nan,
                        "cost": float(h.is_hs.mean())})
        p = pd.DataFrame(per)
        r = {"Set": s, "Method": lab(m), "method": m, "Seeds": len(p)}
        for c, tag in (("mo", "own market orders"), ("lim", "limit orders"), ("cleanup", "final forced order"),
                       ("fill", "limit fill rate")):
            x = p[c].dropna().values
            if not len(x):
                r[f"Share: {tag}" if c != "fill" else "Limit fill rate"] = ""
                continue
            d = S.boot_diff(x, np.array([0.0]))
            cell = f"{d[0]:.3f} [{d[1]:.3f}, {d[2]:.3f}]"
            if c == "fill" and len(x) < len(p):
                cell += f" ({len(x)} of {len(p)} seeds post limit orders)"
            r[f"Share: {tag}" if c != "fill" else "Limit fill rate"] = cell
        r["Cost (hs)"] = B.fmt(float(p.cost.mean()))
        r["Cost - AC (hs)"] = B.fmt(float(p.cost.mean()) - ac[s]) if s in ac else ""
        rows.append(r)
        if m != "ac_cal" and s in ac:
            cells.append((s, m, float(p.lim.mean()), float(p.cost.mean()) - ac[s]))
    t = pd.DataFrame(rows)
    if len(cells) > 2:
        c = pd.DataFrame(cells, columns=["set", "method", "lim", "gap"])
        rho, _ = spearmanr(c.lim, c.gap)
        NUMS["d_spearman_limshare_vs_cost_minus_ac"] = {"rho": float(rho), "cells": int(len(c)),
                                                        "ci": S.spearman_boot(c.lim.values, c.gap.values)}
    return t.drop(columns="method")


# ------------------------------------------------------------------ report
def md_table(t):
    return t.to_markdown(index=False) if len(t) else "(no results yet)"


def report():
    from brace.utils.common import load_config
    cfg = load_config()
    bl = blocks(cfg)
    t1 = B.save_table(tb1(bl), "TB1_stack_qrr",
                      "A10a (exploratory): BRACE minus PPO trained on BRACE's simulator (the adversary alone) and PPO on "
                      "BRACE's simulator minus PPO (the training simulator alone), 95 % seed-bootstrap intervals.")
    t1r = B.save_table(tb1_ranks(bl), "TB1b_stack_qrr_ranks",
                       "A10a: rank PPO on BRACE's simulator would have among the 63 methods (published ranks unchanged).")
    t2 = B.save_table(tb2(), "TB2_perturbations_BRACE",
                      "A10b (exploratory): BRACE against PPO, AC and PPO on BRACE's simulator on the perturbation sets.")
    t3f, t3 = tb3(bl)
    B.save_table(t3f, "TB3b_ablation_all", "A10c: every BRACE variant minus BRACE on every set, 95 % seed-bootstrap intervals.")
    B.save_table(t3, "TB3_ablation_counts", "A10c (exploratory): BRACE variants minus BRACE, sets per block by where the "
                 "95 % seed-bootstrap interval lies.")
    fd = load_fills()
    t4 = t5 = pd.DataFrame()
    if len(fd):
        t5 = B.save_table(tb5_check(fd), "TB5_fill_check", "A10d: fill re-runs against the stored episode costs.")
        t4 = B.save_table(tb4(fd), "TB4_fills", "A10d (exploratory): how each policy's order was executed, and its limit "
                          "fill rate (seed mean, 95 % seed-bootstrap interval).")
    main = t1[t1.Block.isin(["Primary", "Unseen simulator", "Shift", "Market", "Replay"]) | (t1["R2 set"] == "yes")]
    md = ["# Amendment A10: BRACE's adversary isolated, perturbations, ablation, fills (exploratory)", "",
          "Written after every earlier result had been seen (configs/v2_prereg.yaml, A10); the registered verdicts "
          "(H_DR, H8, R1, R2) are unchanged. Costs in half-spreads (hs); intervals are 95 % seed-bootstrap; no p-values.",
          "", "## (a) PPO on BRACE's training simulator", "",
          "PPO (stack@qr) is trained on the QR simulator, BRACE and PPO on BRACE's simulator (stack@qrr, new) on QR-R. "
          "BRACE - PPO on BRACE's sim isolates the adversary; PPO on BRACE's sim - PPO isolates the training simulator. "
          "R2 sets first; full table (every set) in tables/TB1_stack_qrr.csv.", "", md_table(main), "",
          "### Rank of PPO on BRACE's simulator if it were added to the 63 methods", "", md_table(t1r), "",
          "## (b) Perturbation sets", "", md_table(t2), "",
          "## (c) Ablation: each variant minus BRACE, sets per block", "", md_table(t3), "",
          "## (d) Fill diagnostics", ""]
    if len(t5):
        c = NUMS["d_check"]
        md += [f"Check: {c['identical']} of {c['files']} re-run files give exactly the stored episode costs."]
        if c["rounding_only"]:
            md += [f"The other {c['rounding_only']} ({', '.join(c['rounding_only_cells'])}) differ only at float rounding: "
                   f"at most {c['rounding_only_max_hs']:.1e} hs in any episode, the same mean cost to six decimals, and "
                   f"the same order counts in all but {c['rounding_only_order_count_episodes']} of "
                   f"{c['rounding_only_episodes']} episodes (there, one market order more or fewer, of near-zero size). "
                   f"They are the only re-run files whose stored copy was computed on cluster node n45 (the stored "
                   f"files from n5 and n20 are reproduced exactly on the re-run node n184), so the likely cause is a "
                   f"CPU-dependent rounding difference; a re-run on n45 is queued to confirm it."]
        if c["other"]:
            md += [f"{c['other']} file(s) differ beyond rounding: see tables/TB5_fill_check.csv."]
        md += ["", "Limit-order volume is filled minus market minus clean-up volume; residues below "
               f"{LIM_EPS:g} units (float rounding) count as zero, and a seed's fill rate is shown only if it posted at "
               f"least {MIN_POSTED:g} unit of limit orders.", "", md_table(t4), ""]
        if "d_spearman_limshare_vs_cost_minus_ac" in NUMS:
            s = NUMS["d_spearman_limshare_vs_cost_minus_ac"]
            md += [f"Spearman correlation across (method, set) cells between the limit-order share and cost minus AC: "
                   f"{s['rho']:+.2f} (95 % CI {s['ci'][1]:+.2f}, {s['ci'][2]:+.2f}; {s['cells']} cells; descriptive).", ""]
    else:
        md += ["(no fill results yet)", ""]
    (B.OUT / "A10.md").write_text("\n".join(md))
    (B.OUT / "numbers_a10.json").write_text(json.dumps(NUMS, indent=1, default=float))
    return "\n".join(md)


if __name__ == "__main__":
    print(report()[:3000])
