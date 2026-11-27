"""Write configs/base.yaml of BRACE v2 (docs/DESIGN.md) and record the stock roles.

Stock roles (fixed before any v2 data step; rule from the full-data plan, decision D2):
  * the 10 Nasdaq-sample stocks never used in an earlier study -> 4 drawn at random as UNTOUCHED stocks (evaluated
    once, at the end, never used for any choice);
  * the other 16 form the main universe -> 4 HELD-OUT stocks (2 large-tick, 2 small-tick, by median spread in ticks
    on the training days, from the data atlas), 12 TRAINING stocks.
Day split (decision D1, option A): training = the 10 sample days of 2019-2021, validation = 2021-08-13 and the early
close 2025-11-28 (13:00 New York), test = 8-12 Dec 2025, later test = 15 and 18 May and 12 June 2026.
Usage: python -I scripts/v2_make_config.py   (from the full_implementation folder)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brace.data.itch import splits_from_days  # noqa: E402

SEED = 20261118
USED_BEFORE = ["INTC", "AAPL", "GOOG", "MSFT", "AMZN", "NVDA", "TSLA", "AMD", "AVGO", "NFLX"]
NEVER_USED = ["ADBE", "CMCSA", "COST", "CSCO", "FB", "MU", "PEP", "PYPL", "QCOM", "SBUX"]
TRAIN_DAYS = ["2019-01-30", "2019-03-27", "2019-05-30", "2019-07-30", "2019-08-30", "2019-10-18", "2019-10-30",
              "2019-12-30", "2020-01-30", "2021-07-13"]
VAL_DAYS = ["2021-08-13", "2025-11-28"]
TEST_DAYS = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12"]
OOT_DAYS = ["2026-05-15", "2026-05-18", "2026-06-12"]
EARLY_CLOSE = {"2025-11-28": 46800}
ATLAS = Path("/wd/users/s24124/BRACE/data/atlas/equities_nasdaq.csv")


def main():
    rng = np.random.default_rng(SEED)
    untouched = sorted(rng.choice(NEVER_USED, size=4, replace=False).tolist())
    universe = sorted(USED_BEFORE + [s for s in NEVER_USED if s not in untouched])
    at = pd.read_csv(ATLAS)
    at = at[at.date.isin(TRAIN_DAYS) & at.symbol.isin(universe)]
    med = at.groupby("symbol")["spread_ticks_med"].median()
    large = sorted(s for s in universe if med[s] <= 1.5)
    small = sorted(s for s in universe if med[s] > 1.5)
    held = sorted(rng.choice(large, size=2, replace=False).tolist() + rng.choice(small, size=2, replace=False).tolist())
    train = sorted(s for s in universe if s not in held)
    ref = yaml.safe_load(open(ROOT / "configs" / "base_n25_reference.yaml"))
    days = ([{"date": d, "split": "train"} for d in TRAIN_DAYS] + [{"date": d, "split": "val"} for d in VAL_DAYS]
            + [{"date": d, "split": "test"} for d in TEST_DAYS] + [{"date": d, "split": "oot"} for d in OOT_DAYS])
    for d in days:
        if d["date"] in EARLY_CLOSE:
            d["session_end"] = EARLY_CLOSE[d["date"]]
    cfg = ref
    cfg["data"].update({"lobster_date": "2019-01-30..2026-06-12", "assets": universe, "train_assets": train,
                        "heldout_assets": held, "untouched_assets": untouched, "days": days,
                        "itch_dir": "/wd/users/s24124/BRACE/data/itch/lobster"})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    # v2 calibration caps (docs/DESIGN.md 2.6): first 150,000 QR events of every day for the neural fits; day-level
    # epsilon bootstrap (4 resamples of the 10 training days)
    cfg["residual"].update({"per_day_cap": 150000, "bootstrap_unit": "day", "bootstrap_reps": 4, "epochs": 2})
    cfg["sim"]["knn_max_events"] = 400000
    cfg["v2"] = {"seed_roles": SEED, "median_spread_train_days": {s: float(med[s]) for s in universe},
                 "large_tick": large, "small_tick": small}
    # extra evaluation-only markets (scripts/v2_market.py): asset names inside their simulators
    sys.path.insert(0, str(ROOT / "scripts"))
    from v2_market import MARKETS
    cfg["v2_markets"] = {"untouched": untouched, "iex": MARKETS["iex"]["assets"], "chix": MARKETS["chix"]["assets"],
                         "crypto": MARKETS["crypto"]["assets"]}
    out = ROOT / "configs" / "base.yaml"
    with open(out, "w") as f:
        f.write("# BRACE v2 base configuration, written by scripts/v2_make_config.py (docs/DESIGN.md). Do not edit by hand.\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)
    roles = {"seed": SEED, "untouched": untouched, "universe": universe, "train": train, "heldout": held,
             "large_tick": large, "small_tick": small, "median_spread_ticks_train_days": {s: float(med[s]) for s in universe}}
    (ROOT / "docs").mkdir(exist_ok=True)
    json.dump(roles, open(ROOT / "docs" / "stock_roles.json", "w"), indent=1)
    print(json.dumps(roles, indent=1))
    print("splits:", cfg["data"]["splits"])


if __name__ == "__main__":
    main()
