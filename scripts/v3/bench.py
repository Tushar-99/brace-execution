"""v3 W3a (PLAN_V3.md): every stored order re-scored against interval VWAP, interval TWAP of the reference price and
the end-of-horizon reference price (brace.v3.benchmarks), plus arrival.

  python bench.py study   -> out/W3/study_by_set.csv, study_summary.csv (63 methods x 11 replay sets, BRACE v2 files)
  python bench.py fresh   -> out/W3/fresh_by_policy.csv, fresh_orders.npz (rp_fresh, kappa 18.58 outputs of review_A13)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from brace.v3.benchmarks import benchmark_costs, window_benchmarks

BURN_IN = 20.0
V2 = Path("/wd/users/s24124/BRACE_v2/full_implementation/results")
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = Path("/wd/users/s24124/brace_v3/out/W3")
SETS = [("Test week", ["rp_test"]), ("Later test", ["rp_oot"]), ("Held-out stocks", ["rp_heldout_test", "rp_heldout_oot"]),
        ("Untouched, test", ["rp_untouched_test"]), ("Untouched, later", ["rp_untouched_oot"]),
        ("Forty stocks, test", ["rp_ho40_test"]), ("Forty stocks, later", ["rp_ho40_oot"]), ("IEX, test", ["rp_iex_test"]),
        ("IEX, later", ["rp_iex_oot"]), ("CHI-X", ["rp_chix_test"]), ("LOBSTER 2012", ["rp_lob12"])]
BMS = ["arrival", "vwap", "twap", "close"]


def cvar95(x):
    x = x[~np.isnan(x)]
    k = max(1, int(np.ceil(0.05 * len(x))))
    return float(np.sort(x)[-k:].mean())


def costs_for(winpath, ref_parquet, files):
    z = np.load(winpath)
    win = {k: z[k] for k in z.files}
    T = pd.read_parquet(ref_parquet, columns=["T"])["T"].values
    bm = window_benchmarks(win, T, BURN_IN)
    res = {}
    for name, f in files.items():
        res[name] = benchmark_costs(pd.read_parquet(f, columns=["is_hs"])["is_hs"].values, bm)
    return bm, res


def study():
    rows = []
    for label, parts in SETS:
        per = {}                                   # run -> benchmark -> concatenated orders
        share = []
        for s in parts:
            files = {f.stem: f for f in sorted((V2 / "episodes" / s).glob("*.parquet")) if not f.stem.startswith("stack@qrr")}
            bm, res = costs_for(V2 / "replay_windows" / f"{s}_2048.npz", V2 / "episodes" / s / "twap@qrr_s0.parquet", files)
            share.append(np.isfinite(bm["vwap"]).mean())
            for run, c in res.items():
                for k in BMS:
                    per.setdefault(run, {}).setdefault(k, []).append(c[k])
        for run, cs in per.items():
            for k in BMS:
                x = np.concatenate(cs[k])
                rows.append({"set": label, "run": run, "method": run.split("@")[0], "benchmark": k,
                             "mean": float(np.nanmean(x)), "cvar95": cvar95(x), "vwap_defined": float(np.mean(share))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "study_by_run.csv", index=False)
    bym = df.groupby(["set", "method", "benchmark"])[["mean", "cvar95"]].mean().reset_index()
    bym.to_csv(OUT / "study_by_set.csv", index=False)
    summ = bym.groupby(["method", "benchmark"])[["mean", "cvar95"]].mean().reset_index()
    summ.to_csv(OUT / "study_summary.csv", index=False)
    print(summ[summ.method.isin(["twap", "ac_cal", "a9_kl", "stack", "ppo_snes", "brace"])].pivot(
        index="method", columns="benchmark", values="cvar95").round(2))
    print("vwap defined share by set:", df.groupby("set").vwap_defined.first().round(4).to_dict())


def fresh():
    d = A13 / "out_k18" / "E5" / "rp_fresh"
    files = {f.stem: f for f in sorted(d.glob("*.parquet"))}
    ref = d / "run:twap@qrr_s0.parquet"
    bm, res = costs_for(A13 / "roots/fresh/results/replay_windows/rp_fresh_4096.npz", ref, files)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"policy": n, "benchmark": k, "mean": float(np.nanmean(c[k])), "cvar95": cvar95(c[k])}
            for n, c in res.items() for k in BMS]
    pd.DataFrame(rows).to_csv(OUT / "fresh_by_policy.csv", index=False)
    np.savez(OUT / "fresh_orders.npz", **{f"{n}|{k}": c[k] for n, c in res.items() for k in BMS},
             **{f"bm|{k}": v for k, v in bm.items()})
    print("vwap defined:", float(np.isfinite(bm["vwap"]).mean()))
    print(pd.DataFrame(rows).pivot(index="policy", columns="benchmark", values="cvar95").round(2).head(40))


if __name__ == "__main__":
    {"study": study, "fresh": fresh}[sys.argv[1]]()
