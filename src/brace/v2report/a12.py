"""Amendment A12 report (configs/v2_prereg.yaml): fill-calibrated simulators, trade-through replay rule, Q1-Q6.

    python -m brace.v2report.a12 part <ds> [dgx|cl]   (ds = main, iex, chix, nas40) -> <root>/results/v2/a12_part.json
                                                 and <root>/results/v2/tables/A12_*.csv; root = BRACE_A12/<ds> (the
                                                 DGX copy) or BRACE_A12/<ds>_cl (the cluster copy); default = the copy
                                                 of record
    python -m brace.v2report.a12 combine        -> /wd/users/s24124/BRACE_A12/A12.md (+ copy in results/v2 of the main
                                                 study root), numbers_a12.json
Copies (2026-11-21, DGX login node unreachable from 10:52; scripts/a12_make_mirror.py): every fill-calibrated study
exists as the DGX copy BRACE_A12/<ds> and the cluster copy BRACE_A12/<ds>_cl (same code, lists, settings and seeds;
both start from the DGX outputs pulled before the outage). Copy of record per dataset, fixed before any result of
either copy: the one whose complete training was on the cluster first (A12_TRAIN_SYNCED of the DGX copy vs
A12_TRAIN_DONE of the cluster copy). combine reports the copy of record and, where the other copy has a part too, its
verdicts as a reproducibility check.
Roots per dataset: F = the copy's root (fill-calibrated study), O = BRACE_A12/<ds>_orig (the source's policies under
the trade-through rule), Src = the main study or the A11 root (its own episodes under the registered rule). Only the
266 run ids of A11's 64 methods are read (stack@qrr = method stack_qrr). Intervals: 95 % seed-bootstrap of the
difference of seed means (brace.v2report.stats.boot_diff); a difference counts when its interval lies entirely below or
above 0. No p-values; every number is reported.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from brace.v2report import stats as S

A12 = Path("/wd/users/s24124/BRACE_A12")
MAIN = Path("/wd/users/s24124/BRACE_v2/full_implementation")
SRC = {"main": MAIN, "iex": Path("/wd/users/s24124/BRACE_A11/iex"), "chix": Path("/wd/users/s24124/BRACE_A11/chix"),
       "nas40": Path("/wd/users/s24124/BRACE_A11/nas40")}
LABEL = {"main": "Main study (Nasdaq, 12 + 4 stocks)", "iex": "IEX", "chix": "CHI-X Canada", "nas40": "Nasdaq, forty stocks"}
PRIMARY = ["v2_test", "v2_oot", "v2_heldout_test", "v2_heldout_oot"]
SHIFTS = ["e9_hivol", "e9_horizon", "e9_size"]
PERTURB = ["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"]
UNSEEN = ["e5_knn", "e5_abm", "e5_gen"]
SIM_SETS = PRIMARY + PERTURB + SHIFTS + ["v2_val"] + UNSEEN
RP_PRIMARY = ["rp_test", "rp_oot", "rp_heldout_test", "rp_heldout_oot"]
FAMS = ["qr", "qrr", "hawkes", "sdhawkes", "mdqr", "gen", "knn", "abm"]
LIM_EPS, MIN_POSTED = 1e-3, 1.0                               # A10d fill rule


def tt(n):
    return "rp_tt_" + n[3:]


def rids():
    from brace.exp.a11 import all_rids
    return set(all_rids())


RIDS = None


def method_of(rid):
    return "stack_qrr" if rid.startswith("stack@qrr_") else rid.split("@")[0]


_SV: dict = {}


def seed_table(root: Path, s: str):
    """method -> {"mean", "cvar"} per-seed arrays on set s of root (only the 266 run ids of the 64 methods)."""
    global RIDS
    if RIDS is None:
        RIDS = rids()
    key = (str(root), s)
    if key not in _SV:
        d = root / "results" / "episodes" / s
        out = {}
        if d.exists():
            per = {}
            for f in sorted(d.glob("*.parquet")):
                if f.stem not in RIDS:
                    continue
                x = pd.read_parquet(f, columns=["is_hs"]).is_hs.values
                per.setdefault(method_of(f.stem), []).append((float(x.mean()), S.cvar(x)))
            out = {m: {"mean": np.array([a for a, _ in v]), "cvar": np.array([b for _, b in v])} for m, v in per.items()}
        _SV[key] = out
    return _SV[key]


def diff(ta, a, tb, b, meas="mean"):
    if a not in ta or b not in tb:
        return None
    return S.boot_diff(ta[a][meas], tb[b][meas])


def where(t):
    return "missing" if t is None else ("below 0" if t[2] < 0 else ("above 0" if t[1] > 0 else "contains 0"))


def fd(t):
    return "missing" if t is None else f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def fills(root: Path, s: str):
    """method -> per-seed limit fill rate and final-forced share (A10d rule) from results/a10_fills/<s>."""
    d = root / "results" / "a10_fills" / s
    out = {}
    for f in sorted(d.glob("*.parquet")) if d.exists() else []:
        h = pd.read_parquet(f)
        lim = h.vol_lim.where(h.vol_lim.abs() >= LIM_EPS, 0.0)
        po = float(h.vol_posted_lim.sum())
        out.setdefault(method_of(f.stem), []).append(
            {"fill": float(lim.sum() / po) if po >= MIN_POSTED else np.nan,
             "forced": float((h.vol_cleanup / h.vol_total.clip(lower=1e-12)).mean()), "cost": float(h.is_hs.mean())})
    return {m: {k: float(np.nanmean([x[k] for x in v])) if any(np.isfinite(x[k]) for x in v) else None
                for k in ("fill", "forced", "cost")} | {"seeds": len(v)} for m, v in out.items()}


def record_copy(ds: str):
    """'dgx' or 'cl': the copy whose complete training reached the cluster first; None while neither has."""
    s, c = A12 / ds / "logs" / "A12_TRAIN_SYNCED", A12 / f"{ds}_cl" / "logs" / "A12_TRAIN_DONE"
    ts = s.stat().st_mtime if s.exists() else None
    tc = c.stat().st_mtime if c.exists() else None
    if ts is None and tc is None:
        return None
    return "dgx" if tc is None or (ts is not None and ts < tc) else "cl"


def froot(ds: str, copy: str):
    return A12 / (f"{ds}_cl" if copy == "cl" else ds)


def hardware(F: Path):
    """number of the 266 trainings of a root per (host kind, GPU)."""
    n, ids = {}, (RIDS or rids())
    for f in (F / "results" / "runs" / "train").glob("*.json"):
        if f.stem not in ids:
            continue
        h = json.loads(f.read_text()).get("hardware", {})
        k = ("DGX " if str(h.get("hostname", "")).startswith("dgx") else "cluster ") + "/".join(h.get("gpus") or ["?"])
        n[k] = n.get(k, 0) + 1
    return n


def part(ds: str, copy: str | None = None):
    copy = copy or record_copy(ds) or "dgx"
    F, O, Src = froot(ds, copy), A12 / f"{ds}_orig", SRC[ds]
    tab = F / "results" / "v2" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    from brace.exp.a12 import MAIN_RP
    from brace.exp.a11 import REPLAY
    rp = MAIN_RP if ds == "main" else REPLAY
    out = {"dataset": ds, "copy": copy, "record_copy": record_copy(ds), "roots": {"F": str(F), "O": str(O), "Src": str(Src)},
           "training_hardware": hardware(F)}
    # ---- calibration
    cal = {}
    for fam in FAMS:
        p = F / "results" / "a12" / f"fit_{fam}.json"
        if p.exists():
            cal[fam] = json.loads(p.read_text())
    rows = [{"family": fam, "stock": a, **v} for fam, c in cal.items() for a, v in c["assets"].items()]
    pd.DataFrame(rows).to_csv(tab / "A12_eta.csv", index=False)
    out["eta_pooled"] = {fam: c["pooled"] for fam, c in cal.items()}
    out["eta_capped"] = {fam: sum(v["capped"] for v in c["assets"].values()) for fam, c in cal.items()}
    out["eta_n"] = {fam: len(c["assets"]) for fam, c in cal.items()}
    probes = {}
    for sp in ("train", "val"):
        for ru in ("registered", "tt"):
            p = F / "results" / "a12" / f"probe_replay_{sp}_{ru}.json"
            if p.exists():
                r = json.loads(p.read_text())
                probes[f"replay_{sp}_{ru}"] = {f"L{L}": r[f"L{L}"]["ALL"]["fill"] for L in (1, 2, 3)}
    p = F / "results" / "a12" / "check_sim.json"
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            probes[f"sim_{k}"] = {L: v[L]["ALL"]["fill"] for L in ("L1", "L2", "L3")}
    out["probes"] = probes
    # ---- every method, every set (F)
    sets_F = SIM_SETS + rp + [tt(n) for n in rp]
    sc = []
    for s in sets_F:
        for m, v in sorted(seed_table(F, s).items()):
            sc.append({"set": s, "method": m, "seeds": len(v["mean"]), "mean_hs": float(v["mean"].mean()),
                       "cvar95_hs": float(v["cvar"].mean())})
    sc = pd.DataFrame(sc)
    sc.to_csv(tab / "A12_all_methods_all_sets.csv", index=False)
    rk = {}
    if len(sc):
        for meas in ("mean_hs", "cvar95_hs"):
            pv = sc.pivot(index="set", columns="method", values=meas)
            rk[meas] = pv.rank(axis=1)
        pd.concat({k: v for k, v in rk.items()}, axis=1).to_csv(tab / "A12_ranks_per_set.csv")
        out["rank_brace"] = {meas: rk[meas]["brace"].dropna().round(1).to_dict() for meas in rk if "brace" in rk[meas]}
    # ---- calibrated minus source, both rules; source under both rules
    cmp_rows, rule_rows = [], []
    for n in rp:
        for rule, sF, tS in (("registered", n, seed_table(Src, n)), ("trade-through", tt(n), seed_table(O, tt(n)))):
            tF = seed_table(F, sF)
            for m in sorted(set(tF) & set(tS)):
                for meas in ("mean", "cvar"):
                    t = diff(tF, m, tS, m, meas)
                    cmp_rows.append({"set": n, "rule": rule, "method": m, "measure": meas, "calibrated - source": fd(t),
                                     "where": where(t), "d": None if t is None else t[0]})
        tR, tT = seed_table(Src, n), seed_table(O, tt(n))
        for m in sorted(set(tR) & set(tT)):
            for meas in ("mean", "cvar"):
                a, b = tT[m][meas], tR[m][meas]
                rule_rows.append({"set": n, "method": m, "measure": meas, "registered (hs)": float(b.mean()),
                                  "trade-through (hs)": float(a.mean()), "tt - registered": float(a.mean() - b.mean())})
    cmp_t, rule_t = pd.DataFrame(cmp_rows), pd.DataFrame(rule_rows)
    cmp_t.to_csv(tab / "A12_calibrated_minus_source.csv", index=False)
    rule_t.to_csv(tab / "A12_source_both_rules.csv", index=False)
    cs = []
    if len(cmp_t):
        for (rule, m, meas), g in cmp_t.groupby(["rule", "method", "measure"]):
            c = g["where"].value_counts()
            cs.append({"rule": rule, "method": m, "measure": meas, "sets": int((g["where"] != "missing").sum()),
                       "calibrated cheaper": int(c.get("below 0", 0)), "calibrated costlier": int(c.get("above 0", 0)),
                       "contains 0": int(c.get("contains 0", 0)), "median difference (hs)": float(g.d.median())})
    out["calibrated_minus_source_summary"] = cs
    rr = []
    if len(rule_t):
        for n, g in rule_t[rule_t.measure == "mean"].groupby("set"):
            a = g.set_index("method")
            rho = spearmanr(a["registered (hs)"], a["trade-through (hs)"])[0] if len(a) > 2 else None
            rr.append({"set": n, "methods": len(a), "Spearman (rank agreement of the two rules)": rho,
                       "median tt - registered (hs)": float(a["tt - registered"].median())})
    out["rule_effect"] = rr
    # ---- fills
    fl = {"F_v2_test": fills(F, "v2_test"), "F_rp_test": fills(F, "rp_test"), "F_rp_tt_test": fills(F, "rp_tt_test"),
          "Src_v2_test": fills(Src, "v2_test"), "Src_rp_test": fills(Src, "rp_test"), "O_rp_tt_test": fills(O, "rp_tt_test")}
    out["fills"] = fl
    # ---- predictions
    P = {}
    fs, fr = fl["F_v2_test"].get("twap_l1", {}).get("fill"), fl["F_rp_tt_test"].get("twap_l1", {}).get("fill")
    ratio = fs / fr if fs and fr else None
    P["Q1"] = {"text": "twap_l1 limit fill rate, calibrated v2_test / rp_tt_test, between 1/1.5 and 1.5",
               "v2_test": fs, "rp_tt_test": fr, "ratio": ratio,
               "met": (1 / 1.5 <= ratio <= 1.5) if ratio is not None else None}
    for q, rule, mk in (("Q2", "trade-through", tt), ("Q3", "registered", lambda n: n)):
        w = []
        for n in RP_PRIMARY:
            tF = seed_table(F, mk(n))
            tS = seed_table(O, tt(n)) if rule == "trade-through" else seed_table(Src, n)
            w.append(where(diff(tF, "brace", tS, "brace")))
        P[q] = {"text": f"brace calibrated - brace source (mean) below 0 on >= 3 of the 4 primary {rule} replay sets",
                "per_set": dict(zip(RP_PRIMARY, w)), "below": w.count("below 0"),
                "met": (w.count("below 0") >= 3) if "missing" not in w else None}
    w = [where(diff(seed_table(F, tt(n)), "brace", seed_table(F, tt(n)), "ac_cal")) for n in RP_PRIMARY]
    P["Q4"] = {"text": "brace - ac_cal of the calibrated study (mean) below 0 on >= 2 of the 4 primary trade-through sets",
               "per_set": dict(zip(RP_PRIMARY, w)), "below": w.count("below 0"),
               "met": (w.count("below 0") >= 2) if "missing" not in w else None}

    def rho(ts, tr):
        ms = sorted(set(ts) & set(tr))
        if len(ms) < 3:
            return None, len(ms)
        return float(spearmanr([ts[m]["mean"].mean() for m in ms], [tr[m]["mean"].mean() for m in ms])[0]), len(ms)
    rF, nF = rho(seed_table(F, "v2_test"), seed_table(F, "rp_tt_test"))
    rS, nS = rho(seed_table(Src, "v2_test"), seed_table(O, "rp_tt_test"))
    P["Q5"] = {"text": "Spearman (64 methods) between v2_test and rp_tt_test higher in the calibrated study than in the source",
               "calibrated": rF, "source": rS, "methods": [nF, nS],
               "met": (rF > rS) if (rF is not None and rS is not None and nF == 64 and nS == 64) else None}
    w = [where(diff(seed_table(F, s), "brace", seed_table(F, s), "stack_qrr", "cvar")) for s in PRIMARY + SHIFTS + PERTURB]
    P["Q6"] = {"text": "calibrated brace - stack@qrr (CVaR95) below 0 on more of the 13 sets than above 0",
               "below": w.count("below 0"), "above": w.count("above 0"),
               "met": (w.count("below 0") > w.count("above 0")) if "missing" not in w else None}
    out["predictions"] = P
    (F / "results" / "v2").mkdir(parents=True, exist_ok=True)
    (F / "results" / "v2" / "a12_part.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"A12 part {ds} ({copy} copy): " + ", ".join(f"{k}={'met' if v['met'] else ('not met' if v['met'] is False else 'incomplete')}"
                                          for k, v in P.items()))
    return out


def _md(df):
    return df.to_markdown(index=False) if len(df) else "(none)"


def _v(x):
    return "met" if x["met"] else ("not met" if x["met"] is False else "incomplete")


def _part(ds, copy):
    p = froot(ds, copy) / "results" / "v2" / "a12_part.json"
    return json.loads(p.read_text()) if p.exists() else None


def combine():
    parts, other = {}, {}
    for ds in SRC:
        rec = record_copy(ds)
        if rec is None:
            continue
        p = _part(ds, rec)
        if p is not None and p.get("copy", "dgx") == rec:
            parts[ds] = p
            o = _part(ds, "dgx" if rec == "cl" else "cl")
            if o is not None:
                other[ds] = o
    md = ["# Amendment A12: fill-calibrated simulators and the trade-through replay rule", "",
          "Registered in configs/v2_prereg.yaml (A12, 2026-11-21, hash logs/prereg_A12.sha256) before any A12 job; "
          "exploratory as a whole, with Q1-Q6 scored exactly as registered. Costs in half-spreads (hs); intervals are "
          "95 % seed-bootstrap of the difference of seed means; a difference counts when its interval lies entirely "
          "below or above 0.", "", "## Predictions", ""]
    rows = []
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
        r = {"Prediction": q, "Statement": next(iter(parts.values()))["predictions"][q]["text"] if parts else ""}
        for ds, p in parts.items():
            v = p["predictions"][q]
            if q == "Q1":
                det = f"ratio {v['ratio']:.2f}" if v["ratio"] is not None else ""
            elif q == "Q5":
                det = (f"{v['calibrated']:+.2f} vs {v['source']:+.2f}" if v["calibrated"] is not None and v["source"] is not None
                       else "")
            elif q == "Q6":
                det = f"{v['below']} below, {v['above']} above"
            else:
                det = f"{v['below']} of 4 below 0"
            r[LABEL[ds]] = f"{_v(v)} ({det})"
        rows.append(r)
    md += [_md(pd.DataFrame(rows)), ""]
    for ds, p in parts.items():
        md += [f"## {LABEL[ds]}", "",
               f"Copy of record: the {'cluster' if p['copy'] == 'cl' else 'DGX'} copy (its complete training was on the "
               f"cluster first). Trainings by hardware: " + ", ".join(f"{k} {v}" for k, v in p.get("training_hardware", {}).items())
               + ".", "", f"Roots: {p['roots']}. Tables: {p['roots']['F']}/results/v2/tables/A12_*.csv.", ""]
        if ds in other:
            o = other[ds]
            md += [f"Reproducibility check - the other copy ({'cluster' if o['copy'] == 'cl' else 'DGX'}; trainings by "
                   "hardware: " + ", ".join(f"{k} {v}" for k, v in o.get("training_hardware", {}).items()) + "): " +
                   "; ".join(f"{q} {_v(o['predictions'][q])}" for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")) + ".", ""]
        md += ["Fill calibration (eta per training stock; median over stocks; stocks capped at eta = 1 because the "
               "simulator already fills no more than the trade-through replay):", "",
               _md(pd.DataFrame([{"family": f, "median eta": round(p["eta_pooled"][f], 3),
                                  "capped": f"{p['eta_capped'][f]} of {p['eta_n'][f]}"} for f in p["eta_pooled"]])), ""]
        pr = pd.DataFrame(p["probes"]).T
        if len(pr):
            md += ["Probe limit fill rates (TWAP, every child order a limit sell at L; training stocks):", "",
                   pr.round(3).reset_index().rename(columns={"index": "source"}).to_markdown(index=False), ""]
        md += ["Calibrated minus source, every method (counts of replay sets by where the interval lies):", "",
               _md(pd.DataFrame(p["calibrated_minus_source_summary"])), ""]
        md += ["The source study's policies under the two replay rules:", "", _md(pd.DataFrame(p["rule_effect"])), ""]
        fl = [{"where": k, "method": m, **v} for k, mm in p["fills"].items() for m, v in mm.items()]
        md += ["Fills (A10d rule):", "", _md(pd.DataFrame(fl)), ""]
    txt = "\n".join(md)
    (A12 / "A12.md").write_text(txt)
    (MAIN / "results" / "v2" / "A12.md").write_text(txt)
    (MAIN / "results" / "v2" / "numbers_a12.json").write_text(json.dumps({d: p["predictions"] for d, p in parts.items()},
                                                                         indent=1, default=float))
    print(f"A12 report: {A12 / 'A12.md'} ({len(parts)} datasets)")


if __name__ == "__main__":
    if sys.argv[1] == "part":
        part(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        combine()
