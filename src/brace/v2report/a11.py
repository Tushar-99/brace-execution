"""Amendment A11 report (configs/v2_prereg.yaml): per-dataset replication (IEX, CHI-X, Nasdaq-40), predictions P1-P5.

Per dataset root (BRACE_ROOT = /wd/users/s24124/BRACE_A11/<ds>):  python -m brace.v2report.a11 part
    -> <root>/results/v2/a11_part.json and <root>/results/v2/tables/A11_*.csv
Combined (any root; reads the three parts):                       python -m brace.v2report.a11 combine
    -> results/v2/A11.md, results/v2/numbers_a11.json of the main study root

Run ids: the 64 methods trained in the dataset keep the main study's names (stack@qrr = method stack_qrr, the A10
control); the main study's policies evaluated there carry the tag nas (brace@qrr_nas_s0 = method nas_brace). Intervals:
95 % seed-bootstrap of the difference of seed means (brace.v2report.stats.boot_diff; a single-seed schedule is one
seed). A difference counts when its interval lies entirely below or above 0. No p-values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from brace.v2report import build as B
from brace.v2report import stats as S

B.INCLUDE_A10 = True
PRIMARY = ["v2_test", "v2_oot", "v2_heldout_test", "v2_heldout_oot"]
SHIFTS = ["e9_hivol", "e9_horizon", "e9_size"]
PERTURB = ["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"]
UNSEEN = ["e5_knn", "e5_abm", "e5_gen"]
REPLAY = ["rp_test", "rp_oot", "rp_heldout_test", "rp_heldout_oot"]
CROSS = PRIMARY + SHIFTS + PERTURB + REPLAY                  # sets with the Nasdaq-trained policies (A11)
RANKED = PRIMARY + UNSEEN + SHIFTS + REPLAY
P2_SETS = PRIMARY + SHIFTS + PERTURB
VARIANTS = ["brace_lik", "brace_know", "brace_mean", "brace_es", "stack_qrr"]
KEY = ["brace", "stack_qrr", "stack", "ac_cal", "twap", "twap_l1", "ac_lo", "ddqn_place", "ppo_es", "ac_cem"]
DATASETS = {"iex": "IEX", "chix": "CHI-X Canada", "nas40": "Nasdaq, forty more stocks"}
A11_ROOT = Path("/wd/users/s24124/BRACE_A11")
_orig_load = B.load


def load(set_name):
    df = _orig_load(set_name)
    if len(df):
        nas = df.run_id.str.contains("_nas_s")
        df.loc[nas, "method"] = "nas_" + df.loc[nas, "method"]
    return df


B.load = load                                                # build.sets_df looks load up at call time


SV: dict = {}                                                # set -> method -> {"mean": per-seed, "cvar": per-seed}


def seed_table(s):
    """Per-seed mean cost and CVaR95 of every method on set s, computed once (episodes read once, then dropped)."""
    if s not in SV:
        df = load(s)
        out = {}
        for m, g in df.groupby("method") if len(df) else []:
            per = g.groupby("seed").is_hs
            out[m] = {"mean": per.mean().values.astype(float), "cvar": per.apply(lambda v: S.cvar(v.values)).values}
        SV[s] = out
    return SV[s]


def d_(s, a, b, measure="mean"):
    t = seed_table(s)
    if a not in t or b not in t:
        return None
    return S.boot_diff(t[a][measure], t[b][measure])


def where(t):
    return "missing" if t is None else ("below 0" if t[2] < 0 else ("above 0" if t[1] > 0 else "contains 0"))


def fd(t):
    return "missing" if t is None else f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def all_sets():
    return sorted(p.name for p in B.EP.iterdir() if p.is_dir()) if B.EP.exists() else []


def scores(sets):
    rows = []
    for s in sets:
        for m, v in sorted(seed_table(s).items()):
            rows.append({"set": s, "method": m, "seeds": len(v["mean"]), "mean_hs": float(v["mean"].mean()),
                         "cvar95_hs": float(v["cvar"].mean())})
    return pd.DataFrame(rows)


def ranks(sc):
    loc = sc[~sc.method.str.startswith("nas_")]
    out = []
    for meas in ("mean_hs", "cvar95_hs"):
        p = loc[loc.set.isin(RANKED)].pivot(index="set", columns="method", values=meas)
        r = p.rank(axis=1)
        out.append(pd.DataFrame({f"avg rank ({meas[:-3]})": r.mean(), f"sets ({meas[:-3]})": r.notna().sum()}))
    t = pd.concat(out, axis=1)
    t["n_methods"] = int(loc.method.nunique())
    return t.sort_values("avg rank (mean)")


def fill_rates():
    """Per-seed limit fill rate (A10d rule) of the fill policies on v2_test and rp_test."""
    from brace.v2report import a10
    f = a10.load_fills()
    out = {}
    if not len(f):
        return out, pd.DataFrame()
    for (s, m), g in f.groupby(["eval_set", "method"]):
        per = []
        for _, h in g.groupby("seed"):
            lim = h.vol_lim.where(h.vol_lim.abs() >= a10.LIM_EPS, 0.0)
            po = float(h.vol_posted_lim.sum())
            per.append({"fill": float(lim.sum() / po) if po >= a10.MIN_POSTED else np.nan,
                        "cleanup": float((h.vol_cleanup / h.vol_total.clip(lower=1e-12)).mean())})
        p = pd.DataFrame(per)
        out.setdefault(s, {})[m] = {"fill_mean_over_seeds": float(p.fill.mean()) if p.fill.notna().any() else None,
                                    "seeds_with_limits": int(p.fill.notna().sum()), "seeds": int(len(p)),
                                    "final_forced_share": float(p.cleanup.mean())}
    return out, a10.tb4(f)


def calib_quality():
    from brace.v2report import extension as X
    L = X.calib_losses()
    rows = []
    for p, v in sorted(L.items()):
        for a, x in sorted(v.items()):
            rows.append({"simulator": p, "asset": a, "loss": x, "flagged (loss > 1)": x > X.FLAG})
    return pd.DataFrame(rows)


def part():
    from brace.utils.common import load_config
    cfg = load_config()
    ds = cfg["v2"]["a11_dataset"]
    tab = B.TAB
    tab.mkdir(parents=True, exist_ok=True)
    sets = all_sets()
    sc = scores(sets)
    sc.to_csv(tab / "A11_all_methods_all_sets.csv", index=False)
    rk = ranks(sc)
    rk.to_csv(tab / "A11_ranks.csv")
    pos, adv, abl, nas = [], [], [], []
    for s in sets:
        ms = set(seed_table(s))
        if "brace" not in ms:
            continue
        for meas in ("mean", "cvar"):
            r = {"set": s, "measure": meas}
            for ref in ("ac_cal", "stack", "stack_qrr"):
                t = d_(s, "brace", ref, meas)
                r[f"brace - {ref}"], r[f"where vs {ref}"] = fd(t), where(t)
                r[f"_d_{ref}"] = t
            pos.append(r)
            t = d_(s, "stack_qrr", "stack", meas)
            adv.append({"set": s, "measure": meas, "brace - stack@qrr": r["brace - stack_qrr"],
                        "where": r["where vs stack_qrr"], "stack@qrr - stack": fd(t), "where (sim)": where(t)})
            for v in VARIANTS:
                t = d_(s, v, "brace", meas)
                abl.append({"set": s, "measure": meas, "variant": v, "variant - brace": fd(t), "where": where(t)})
        if s in CROSS:
            for m in sorted(x for x in ms if not x.startswith("nas_")):
                if f"nas_{m}" not in ms:
                    continue
                for meas in ("mean", "cvar"):
                    t = d_(s, m, f"nas_{m}", meas)
                    nas.append({"set": s, "method": m, "measure": meas, "here - nas": fd(t), "where": where(t),
                                "d": None if t is None else t[0]})
    pos_t = pd.DataFrame(pos)
    pos_t.drop(columns=[c for c in pos_t.columns if c.startswith("_d_")]).to_csv(tab / "A11_brace_position.csv", index=False)
    pd.DataFrame(adv).to_csv(tab / "A11_adversary_isolated.csv", index=False)
    abl_t = pd.DataFrame(abl)
    abl_t.to_csv(tab / "A11_ablation_all.csv", index=False)
    nas_t = pd.DataFrame(nas)
    nas_t.to_csv(tab / "A11_here_minus_nasdaq.csv", index=False)
    fr, fills_t = fill_rates()
    if len(fills_t):
        fills_t.to_csv(tab / "A11_fills.csv", index=False)
    cq = calib_quality()
    cq.to_csv(tab / "A11_calibration_quality.csv", index=False)

    def cell(s, ref, meas):
        x = pos_t[(pos_t.set == s) & (pos_t.measure == meas)]
        return None if not len(x) else x.iloc[0][f"_d_{ref}"]
    # ---- predictions
    P = {}
    w = [where(cell(s, "stack_qrr", "mean")) for s in PERTURB]
    P["P1"] = {"text": "brace - stack@qrr (mean) below 0 on >= 5 of the 6 perturbation sets",
               "below": w.count("below 0"), "of": len(PERTURB), "missing": w.count("missing"),
               "met": (w.count("below 0") >= 5) if "missing" not in w else None}
    w = [where(cell(s, "stack_qrr", "cvar")) for s in P2_SETS]
    P["P2"] = {"text": "brace - stack@qrr (CVaR95) below 0 on more of the 13 sets than above 0",
               "below": w.count("below 0"), "above": w.count("above 0"), "of": len(P2_SETS), "missing": w.count("missing"),
               "met": (w.count("below 0") > w.count("above 0")) if "missing" not in w else None}
    w = [where(cell(s, "ac_cal", "mean")) for s in REPLAY]
    P["P3"] = {"text": "brace - ac_cal (mean) below 0 on at most 1 of the 4 replay sets",
               "below": w.count("below 0"), "of": len(REPLAY), "missing": w.count("missing"),
               "met": (w.count("below 0") <= 1) if "missing" not in w else None}
    fv, fr_ = (fr.get("v2_test", {}).get("brace", {}).get("fill_mean_over_seeds"),
               fr.get("rp_test", {}).get("brace", {}).get("fill_mean_over_seeds"))
    P["P4"] = {"text": "BRACE's limit fill rate (mean over seeds) lower on rp_test than on v2_test", "v2_test": fv,
               "rp_test": fr_, "met": (fr_ < fv) if (fv is not None and fr_ is not None) else None}
    w = []
    for s in PRIMARY:
        x = nas_t[(nas_t.set == s) & (nas_t.method == "brace") & (nas_t.measure == "mean")] if len(nas_t) else nas_t
        w.append(x.iloc[0]["where"] if len(x) else "missing")
    P["P5"] = {"text": "brace trained here - brace trained on Nasdaq (mean) below 0 on >= 3 of the 4 primary sets",
               "below": w.count("below 0"), "of": len(PRIMARY), "per_set": dict(zip(PRIMARY, w)),
               "missing": w.count("missing"), "met": (w.count("below 0") >= 3) if "missing" not in w else None}
    # ---- summaries for the markdown
    key = sc[sc.method.isin(KEY) & sc.set.isin(PRIMARY + REPLAY + SHIFTS + UNSEEN)]
    key_p = key.pivot(index="method", columns="set", values="mean_hs").reindex(KEY)
    key_c = key.pivot(index="method", columns="set", values="cvar95_hs").reindex(KEY)
    blk = {**{s: "Primary" for s in PRIMARY}, **{s: "Shift" for s in SHIFTS}, **{s: "Perturbation" for s in PERTURB},
           **{s: "Unseen simulator" for s in UNSEEN}, **{s: "Replay" for s in REPLAY}}
    cnt = []
    if len(abl_t):
        a = abl_t.assign(block=abl_t.set.map(lambda s: blk.get(s, "Day / other")))
        for (v, meas, b), g in a.groupby(["variant", "measure", "block"]):
            c = g["where"].value_counts()
            cnt.append({"variant": v, "measure": meas, "block": b, "sets": int((g["where"] != "missing").sum()),
                        "variant cheaper": int(c.get("below 0", 0)), "variant costlier": int(c.get("above 0", 0)),
                        "contains 0": int(c.get("contains 0", 0))})
    nas_sum = []
    if len(nas_t):
        for (m, meas), g in nas_t.groupby(["method", "measure"]):
            c = g["where"].value_counts()
            nas_sum.append({"method": m, "measure": meas, "sets": int((g["where"] != "missing").sum()),
                            "trained here cheaper": int(c.get("below 0", 0)), "trained here costlier": int(c.get("above 0", 0)),
                            "contains 0": int(c.get("contains 0", 0)), "median difference (hs)": float(g.d.median())})
    pos_key = pos_t[pos_t.set.isin(PRIMARY + SHIFTS + PERTURB + UNSEEN + REPLAY + ["v2_val"])].drop(
        columns=[c for c in pos_t.columns if c.startswith("_d_")])
    out = {"dataset": ds, "root": str(B.RESULTS.parent), "sets": sets, "n_sets": len(sets),
           "methods_here": int(sc[~sc.method.str.startswith("nas_")].method.nunique()),
           "predictions": P, "fills": fr,
           "key_mean": key_p.round(3).to_dict(), "key_cvar": key_c.round(3).to_dict(),
           "ranks_top": rk.head(12).round(2).reset_index().rename(columns={"index": "method"}).to_dict("records"),
           "rank_brace": rk.loc["brace"].round(2).to_dict() if "brace" in rk.index else None,
           "rank_stack_qrr": rk.loc["stack_qrr"].round(2).to_dict() if "stack_qrr" in rk.index else None,
           "brace_position": pos_key.to_dict("records"), "ablation_counts": cnt, "nas_summary": nas_sum,
           "calibration": {"assets": int(cq.asset.nunique()) if len(cq) else 0,
                           "flagged": cq[cq["flagged (loss > 1)"]].to_dict("records") if len(cq) else [],
                           "median_loss": float(cq.loss.median()) if len(cq) else None}}
    (B.OUT / "a11_part.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"A11 part {ds}: {len(sets)} sets, predictions " +
          ", ".join(f"{k}={'met' if v['met'] else ('not met' if v['met'] is False else 'incomplete')}" for k, v in P.items()))
    return out


# ------------------------------------------------------------------ combined report
def _md(df):
    return df.to_markdown(index=False) if len(df) else "(none)"


def combine():
    parts = {}
    for ds in DATASETS:
        p = A11_ROOT / ds / "results" / "v2" / "a11_part.json"
        if p.exists():
            parts[ds] = json.loads(p.read_text())
    md = ["# Amendment A11: per-dataset replication (IEX, CHI-X, Nasdaq-40)", "",
          "Registered in configs/v2_prereg.yaml (A11, 2026-11-20) before any A11 step; exploratory as a whole, with the "
          "predictions P1-P5 scored exactly as registered. Each dataset is its own study (all 64 methods: the 63 of A6 "
          "plus the A10 control stack@qrr, trained and tested inside the dataset with the main study's code and "
          "settings). Costs in half-spreads (hs); intervals are 95 % seed-bootstrap of the difference of seed means; "
          "a difference counts when its interval lies entirely below or above 0. Every number is reported.", "",
          "## Predictions", ""]
    rows = []
    for k in ("P1", "P2", "P3", "P4", "P5"):
        r = {"Prediction": k, "Statement": next(iter(parts.values()))["predictions"][k]["text"] if parts else ""}
        for ds, lab in DATASETS.items():
            if ds not in parts:
                r[lab] = "not run"
                continue
            v = parts[ds]["predictions"][k]
            verdict = "met" if v["met"] else ("not met" if v["met"] is False else "incomplete")
            if k == "P4":
                det = f"{v['rp_test']:.3f} vs {v['v2_test']:.3f}" if v["rp_test"] is not None and v["v2_test"] is not None else ""
                if v["met"] is None and v.get("missing", 0) == 0:   # the sets ran, but a fill rate is undefined
                    verdict = "not evaluable"
                    det = "; ".join(f"{s}: " + (f"{v[s]:.3f}" if v[s] is not None else
                                                 "no seed posts limit orders") for s in ("rp_test", "v2_test"))
            elif k == "P2":
                det = f"{v['below']} below, {v['above']} above of {v['of']}"
            else:
                det = f"{v['below']} of {v['of']} below 0"
            r[lab] = f"{verdict} ({det})"
        rows.append(r)
    md += [_md(pd.DataFrame(rows)), ""]
    md += ["Incident (2026-11-20, docs/PROGRESS.md): the first replay run of the Nasdaq-trained policies on the cluster "
           "loaded the base policies, ensemble members and behaviour prior of hybrids / ensembles / prior-based "
           "policies from the dataset's root instead of the main study (152 of 266 policies). The fix "
           "(brace.exp.common.load_policy, linked policies resolve everything in the study they were trained in) went "
           "in before any DGX evaluation of those policies; every affected cluster output was moved to "
           "results/_superseded_nasfix_20261120 and re-run. No superseded output is used here.", ""]
    for ds, lab in DATASETS.items():
        if ds not in parts:
            continue
        p = parts[ds]
        md += [f"## {lab} ({ds})", "",
               f"Study root {p['root']}; {p['n_sets']} evaluation sets; {p['methods_here']} methods trained here. "
               f"Tables: {p['root']}/results/v2/tables/A11_*.csv (every method on every set, ranks, BRACE position, "
               f"adversary isolated, ablation, trained here minus trained on Nasdaq, fills, calibration quality).", ""]
        c = p["calibration"]
        fg = c["flagged"]
        per = pd.Series([x["simulator"] for x in fg]).value_counts() if fg else pd.Series(dtype=int)
        worst = sorted(fg, key=lambda x: -x["loss"])[:10]
        fl = (f"{len(fg)} flagged (per fitted set: " + ", ".join(f"{k} {v}" for k, v in per.items()) + "); worst 10: "
              + ", ".join(f"{x['asset']} ({x['simulator']}, {x['loss']:.2f})" for x in worst)
              + "; every record in A11_calibration_quality.csv") if fg else "none flagged"
        md += [f"Calibration quality (A7 rule, loss > 1 flagged): {c['assets']} assets, median loss "
               f"{c['median_loss']:.2f}; {fl}." if c["median_loss"] is not None else
               "Calibration quality: no calibration records found.", ""]
        km = pd.DataFrame(p["key_mean"])
        if len(km):
            cols = [s for s in PRIMARY + REPLAY + SHIFTS + UNSEEN if s in km.columns]
            md += ["Mean cost (hs), seed mean, selected methods (all 64 in the CSV):", "",
                   km[cols].round(2).reset_index().rename(columns={"index": "method"}).to_markdown(index=False), ""]
        kc = pd.DataFrame(p["key_cvar"])
        if len(kc):
            cols = [s for s in PRIMARY + REPLAY + SHIFTS + UNSEEN if s in kc.columns]
            md += ["CVaR95 (hs), seed mean:", "",
                   kc[cols].round(2).reset_index().rename(columns={"index": "method"}).to_markdown(index=False), ""]
        md += ["Average rank over the ranked sets (primary, unseen, shift, replay; 64 methods), top 12:", "",
               _md(pd.DataFrame(p["ranks_top"])), ""]
        if p["rank_brace"]:
            rk = lambda r: (f"average rank {r['avg rank (mean)']:.1f} of {int(r['n_methods'])} by mean and "
                            f"{r['avg rank (cvar95)']:.1f} by CVaR95 over {int(r['sets (mean)'])} sets") if r else "not ranked"
            md += [f"BRACE: {rk(p['rank_brace'])}; stack@qrr: {rk(p['rank_stack_qrr'])}.", ""]
        md += ["BRACE position (brace - ac_cal, brace - stack, brace - stack@qrr):", "", _md(pd.DataFrame(p["brace_position"])), ""]
        md += ["Ablation and control: variant - brace, sets per block by where the interval lies:", "",
               _md(pd.DataFrame(p["ablation_counts"])), ""]
        ns = pd.DataFrame(p["nas_summary"])
        md += ["Trained here minus trained on Nasdaq (same method), over the primary, shift, perturbation and replay "
               "sets:", "", _md(ns), ""]
        f = p["fills"]
        if f:
            rows = [{"set": s, "method": m, **v} for s, mm in f.items() for m, v in mm.items()]
            md += ["Fills (A10d rule; limit fill rate = mean over seeds that post limit orders):", "",
                   _md(pd.DataFrame(rows)), ""]
    out = B.OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "A11.md").write_text("\n".join(md))
    (out / "numbers_a11.json").write_text(json.dumps({ds: p["predictions"] for ds, p in parts.items()}, indent=1,
                                                     default=float))
    print(f"A11 report: {out / 'A11.md'} ({len(parts)} datasets)")


if __name__ == "__main__":
    {"part": part, "combine": combine}[sys.argv[1]]()
