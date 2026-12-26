"""v5 (PLAN_V5_nasdaq.md): the S1-S3 pipeline on a second venue, Nasdaq (TotalView-ITCH sample days, 10-level books).

Same steps and library calls as u25_build.py (data, tables) and v4c_build.py (deep, win); only the books, days and the
name of Meta Platforms differ (asset FB, read as META from 2022-06-09 by brace.data.itch.symbol_on).

  python v5_build.py days                                  -> roots/nq_v5/nq_days.json (asserts the plan's 19 days)
  BRACE_ROOT=roots/nq_v5/markets/nqv5 python v5_build.py data TICKER   -> events_<TICKER>.parquet, meta_<TICKER>.json
  BRACE_ROOT=roots/nq_v5/markets/nqv5 python v5_build.py tables        -> roots/nq_v5/data/processed/sim_params_nqv5_oot.pt
  BRACE_ROOT=roots/nq_v5/markets/nqv5 python v5_build.py deep TICKER   -> roots/nq_deep/deep_<TICKER>.npz (gate G1)
  BRACE_ROOT=roots/nq_v5              python v5_build.py win NAME      -> roots/nq_deep/deepwin_<NAME>_4096.npz (gate G2)
(the registered windows of NAME are built first by build_win.py tasks/v5_<NAME>_spec.json 4096, BRACE_ROOT=roots/nq_v5)
"""
import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
V3 = Path("/wd/users/s24124/brace_v3")
NQ = V3 / "roots/nq_v5"
REG = NQ / "markets/nqv5/data/processed"
OUT = V3 / "roots/nq_deep"
LOB = Path("/wd/users/s24124/BRACE/data/itch/lobster")
ASSETS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "FB", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
          "QCOM", "TSLA"]                                  # the 16 of S1-S3, Meta Platforms as FB (position of META)
EARLY_CLOSE = {"2025-11-28"}
PLAN_DAYS = ["2019-01-30", "2019-03-27", "2019-05-30", "2019-07-30", "2019-08-30", "2019-10-18", "2019-10-30",
             "2019-12-30", "2020-01-30", "2021-07-13", "2021-08-13", "2025-12-08", "2025-12-09", "2025-12-10",
             "2025-12-11", "2025-12-12", "2026-05-15", "2026-05-18", "2026-06-12"]
DAYS_JSON = NQ / "nq_days.json"


def candidate_days():
    from brace.data.itch import symbol_on
    dates = sorted({p.name.split("_")[1] for p in LOB.glob("AAPL_*_lob10.npz")})
    return [d for d in dates if all((LOB / f"{symbol_on(t, d)}_{d}_lob10.npz").exists() for t in ASSETS)]


def market_cfg(days):
    import yaml
    from brace.data.itch import splits_from_days
    cfg = copy.deepcopy(yaml.safe_load(open(F / "configs" / "base.yaml")))
    cfg["data"].update({"itch_dir": str(LOB), "assets": ASSETS, "train_assets": ASSETS, "heldout_assets": [],
                        "days": [{"date": d, "split": "oot"} for d in days]})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    return cfg


def days_step():
    if DAYS_JSON.exists():
        print("exists:", DAYS_JSON)
        return
    cand = candidate_days()
    days = [d for d in cand if d not in EARLY_CLOSE]
    assert days == PLAN_DAYS, (cand, days)
    DAYS_JSON.write_text(json.dumps({"days": days, "candidates": cand, "dropped_early_close": sorted(EARLY_CLOSE),
                                     "rule": "every day with books of all 16 stocks, minus early closes (PLAN_V5)"}, indent=1))
    print(f"{len(days)} days")


def data_step(tk):
    from brace.data.itch import process_asset
    from brace.utils import common as C
    assert Path(C.DATA_PROC).resolve() == REG.resolve(), C.DATA_PROC
    REG.mkdir(parents=True, exist_ok=True)
    p, mp = REG / f"events_{tk}.parquet", REG / f"meta_{tk}.json"
    if p.exists() and mp.exists():
        print(f"{tk}: cached")
        return
    cfg = market_cfg(json.load(open(DAYS_JSON))["days"])
    r = process_asset(tk, cfg)
    cols = [c for c in r["events"].columns if c != "grp"]
    tmp = p.with_suffix(".tmp.parquet")
    r["events"][cols].to_parquet(tmp, index=False)
    tmp.replace(p)
    C.save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
    print(f"NQ_DATA_DONE {tk} {r['stats'].get('n_events_qr')} QR events", flush=True)


def tables_step():
    import torch
    from brace.calib import fit as F_
    out = NQ / "data/processed/sim_params_nqv5_oot.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    tab, ex = F_.build_tables(market_cfg(json.load(open(DAYS_JSON))["days"]), split="oot", assets=ASSETS)
    torch.save({"tables": tab}, out)
    print(f"saved {out}: {tab.names}", flush=True)


def deep_step(tk):
    from brace.v3.depth import build_deep_lowmem
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"deep_{tk}.npz"
    if p.exists():
        print(f"{tk}: exists")
        return
    r = build_deep_lowmem(tk, REG / f"events_{tk}.parquet", market_cfg(json.load(open(DAYS_JSON))["days"]), OUT)
    (OUT / f"deep_{tk}.json").write_text(json.dumps(r["gate"], indent=1))
    print(tk, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    tmp = OUT / f".deep_{tk}.tmp.npz"
    np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
    tmp.replace(p)
    for k in ("dq", "dqp"):
        (OUT / f".deep_{tk}.{k}.npy").unlink(missing_ok=True)


def win_step(name, B=4096):
    from brace.replay.replay import BURN_IN
    from brace.v3.depth import deep_windows_lowmem
    spec = json.loads((V3 / f"tasks/v5_{name}_spec.json").read_text())
    with np.load(NQ / f"results/replay_windows/{name}_{B}.npz") as z:
        w = {k: z[k] for k in z.files}
    r = deep_windows_lowmem(spec, w, REG, OUT, B, BURN_IN)
    (OUT / f"deepwin_{name}_{B}.json").write_text(json.dumps(r["gate"], indent=1))
    print(name, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    np.savez(OUT / f"deepwin_{name}_{B}.npz", qd=r["qd"], q0d=r["q0d"])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "days":
        days_step()
    elif mode == "tables":
        tables_step()
    else:
        {"data": data_step, "deep": deep_step, "win": win_step}[mode](sys.argv[2])
