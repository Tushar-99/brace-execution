"""U25: untouched IEX days of 2025 (Jan-Oct), built by the same pipeline as the fresh days (copy of fresh_build.py).
Days: every 16-stock IEX day 2025-01-01..2025-10-31, minus the 10 month-end training days and the validation day of
the study's IEX retraining (configs/v2_prereg.yaml), minus early closes (same rule), then every second day in date
order starting with the first (index 0, 2, 4, ...). Fixed before any U25 file is built or read.

  BRACE_ROOT=<A13>/roots/fresh/markets/iexfresh python fresh_build.py days
  BRACE_ROOT=<A13>/roots/fresh/markets/iexfresh python fresh_build.py data TICKER
  BRACE_ROOT=<A13>/roots/fresh/markets/iexfresh python fresh_build.py tables
days   : every day with books of all 16 stocks in BRACE/data/iex/lobster; a day is dropped if the median (over the 16
         stocks) of its last book time is before 15:50 New York (57,000 s) -> fresh_days.json (written once)
data   : brace.data.itch.process_asset (per-day normalisation, as scripts/v2_market.py data iex) -> events parquet
tables : brace.calib.fit.build_tables of the fresh period -> roots/u25/data/processed/sim_params_iexu25_oot.pt
         (constants only; no simulator is fitted; no policy is trained or selected on these days)
"""
import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
FRESH = A13 / "roots" / "u25"
LOB = Path("/wd/users/s24124/BRACE/data/iex/lobster")
ASSETS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
          "QCOM", "TSLA"]
LO, HI = "2025-01-01", "2025-10-31"
DAYS_JSON = FRESH / "u25_days.json"


def candidate_days():
    per = {}
    for t in ASSETS:
        for p in LOB.glob(f"{t}_2025-*_lob10.npz"):
            d = p.name.split("_")[1]
            if LO <= d <= HI:
                per.setdefault(d, set()).add(t)
    return sorted(d for d, s in per.items() if len(s) == len(ASSETS))


def market_cfg(days):
    import yaml
    from brace.data.itch import splits_from_days
    cfg = copy.deepcopy(yaml.safe_load(open(F / "configs" / "base.yaml")))
    cfg["data"].update({"itch_dir": str(LOB), "assets": ASSETS, "train_assets": ASSETS, "heldout_assets": [],
                        "days": [{"date": d, "split": "oot"} for d in days]})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    return cfg


def main():
    mode = sys.argv[1]
    if mode == "days":
        if DAYS_JSON.exists():
            print("exists:", DAYS_JSON)
            return
        days, dropped = [], {}
        for d in candidate_days():
            last = [float(np.load(LOB / f"{t}_{d}_lob10.npz")["time"][-1]) for t in ASSETS]
            med = float(np.median(last))
            (days.append(d) if med >= 57000.0 else dropped.__setitem__(d, med))
        used = {"2025-01-31", "2025-02-28", "2025-03-31", "2025-04-30", "2025-05-30", "2025-06-30", "2025-07-31",
                "2025-08-29", "2025-09-30", "2025-10-31", "2025-11-14", "2025-11-28"}
        pool = [d for d in days if d not in used]
        days = pool[0::2]
        DAYS_JSON.write_text(json.dumps({"days": days, "pool_size": len(pool), "excluded_used": sorted(used), "dropped_early_close": dropped, "rule": "median last book "
                                         "time over the 16 stocks >= 57000 s; then every second day of the pool", "range": [LO, HI]}, indent=1))
        print(f"{len(days)} days kept, {len(dropped)} dropped: {dropped}")
        return
    from brace.utils import common as C
    days = json.load(open(DAYS_JSON))["days"]
    cfg = market_cfg(days)
    C.DATA_PROC.mkdir(parents=True, exist_ok=True)
    if mode == "data":
        from brace.data.itch import process_asset
        tk = sys.argv[2]
        p, mp = C.DATA_PROC / f"events_{tk}.parquet", C.DATA_PROC / f"meta_{tk}.json"
        if p.exists() and mp.exists():
            print(f"{tk}: cached")
            return
        r = process_asset(tk, cfg)
        cols = [c for c in r["events"].columns if c != "grp"]
        tmp = p.with_suffix(".tmp.parquet")
        r["events"][cols].to_parquet(tmp, index=False)
        tmp.replace(p)
        C.save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
        print(f"FRESH_DATA_DONE {tk} {r['stats'].get('n_events_qr')} QR events", flush=True)
        return
    if mode == "tables":
        import torch
        from brace.calib import fit as F_
        out = FRESH / "data" / "processed" / "sim_params_iexu25_oot.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        tab, ex = F_.build_tables(cfg, split="oot", assets=ASSETS)
        torch.save({"tables": tab}, out)
        print(f"saved {out}: {tab.names}", flush=True)
        return
    raise SystemExit(mode)


if __name__ == "__main__":
    main()
