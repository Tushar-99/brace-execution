"""Amendment A11 (configs/v2_prereg.yaml): write the study root of one dataset, /wd/users/s24124/BRACE_A11/<name>.

Its configs/base.yaml is the main study's (configs/base.yaml) with only the data block (assets, roles, days, splits,
book folder) and the v2 role fields changed, and no extra markets (v2_markets empty). Stock roles follow A11:
  iex   : the main study's roles (META for FB)
  chix  : 21 stocks; held-out drawn with default_rng(20261118), stratified by tick size (data atlas, spread_ticks_med)
  nas40 : the A9 stocks with >= 1 visible execution on every training and validation day (rebuilt books, data-atlas
          statistics in <root>/data/atlas_train.csv); held-out drawn as for chix
Usage (from the full_implementation folder):
  python -I scripts/a11_make_config.py iex|chix
  python -I scripts/a11_make_config.py nas40 --days-only     (provisional config: days and book folder, for the
                                                              book rebuild / atlas; no roles yet)
  python -I scripts/a11_make_config.py nas40                 (final, after data/atlas_train.csv exists)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

F = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F / "src"))
from brace.data.itch import splits_from_days  # noqa: E402

A11 = Path("/wd/users/s24124/BRACE_A11")
SEED = 20261118
ATLAS_VENUES = Path("/wd/users/s24124/BRACE/data/atlas/equities_venues.csv")
MAIN = yaml.safe_load(open(F / "configs" / "base.yaml"))
MAIN_DAYS = [(d["date"], d["split"]) for d in MAIN["data"]["days"]]          # 10 train, 2 val, 5 test, 3 oot
EARLY_CLOSE = {"2025-11-28": 46800}

DATASETS = {
    "iex": {
        "itch_dir": "/wd/users/s24124/BRACE/data/iex/lobster",
        "assets": ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP",
                   "PYPL", "QCOM", "TSLA"],
        "days": ([(d, "train") for d in ["2025-01-31", "2025-02-28", "2025-03-31", "2025-04-30", "2025-05-30",
                                         "2025-06-30", "2025-07-31", "2025-08-29", "2025-09-30", "2025-10-31"]]
                 + [("2025-11-14", "val"), ("2025-11-28", "val")]
                 + [(d, s) for d, s in MAIN_DAYS if s in ("test", "oot")]),
    },
    "chix": {
        "itch_dir": "/wd/users/s24124/BRACE/data/chix/lobster",
        "assets": ["ABX", "BAM-A", "BCE", "BMO", "BNS", "CM", "CNQ", "CNR", "CP", "ENB", "FTS", "MFC", "PPL", "RY", "SHOP",
                   "SLF", "SU", "T", "TD", "TRP", "XIU"],
        "days": ([(d, "train") for d in ["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03", "2020-09-04",
                                         "2020-09-08", "2020-09-09", "2020-09-10"]]
                 + [("2020-09-11", "val"), ("2020-09-14", "val")]
                 + [(d, "test") for d in ["2020-09-15", "2020-09-16", "2020-09-17", "2020-09-18", "2020-09-21",
                                          "2020-09-22"]]
                 + [(d, "oot") for d in ["2020-09-23", "2020-09-24", "2020-09-25", "2020-09-28", "2020-09-29",
                                         "2020-09-30"]]),
    },
    "nas40": {
        "itch_dir": str(A11 / "nas40" / "data" / "lobster"),
        "assets": [str(s) for s in MAIN["v2_markets"]["ho40"]],
        "days": MAIN_DAYS,
    },
}


def half_up(x):
    return int(np.floor(x + 0.5))


def draw_roles(universe, med):
    """A11 rule: n_held = round_half_up(n/4), stratified by tick size (large tick if median spread <= 1.5 ticks)."""
    n = len(universe)
    nh = half_up(n / 4)
    large = sorted(s for s in universe if med[s] <= 1.5)
    small = sorted(s for s in universe if med[s] > 1.5)
    kl = min(len(large), half_up(nh * len(large) / n))
    ks = nh - kl
    rng = np.random.default_rng(SEED)
    held = sorted(rng.choice(large, size=kl, replace=False).tolist() + rng.choice(small, size=ks, replace=False).tolist())
    train = sorted(s for s in universe if s not in held)
    return train, held, large, small


def main():
    name = sys.argv[1]
    days_only = "--days-only" in sys.argv
    spec = DATASETS[name]
    root = A11 / name
    for d in ("configs", "data/processed", "results", "checkpoints/policies", "logs", "docs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    days = [{"date": d, "split": s} for d, s in spec["days"]]
    for d in days:
        if d["date"] in EARLY_CLOSE:
            d["session_end"] = EARLY_CLOSE[d["date"]]
    train_days = [d for d, s in spec["days"] if s == "train"]
    val_days = [d for d, s in spec["days"] if s == "val"]
    universe = list(spec["assets"])
    note = {}
    if name == "iex":
        held = ["AMD", "INTC", "META", "NVDA"]                       # the main study's held-out stocks (FB -> META)
        train = sorted(s for s in universe if s not in held)
        assert train == sorted(MAIN["data"]["train_assets"]), train
        med = None
        large = small = None
    elif days_only:
        train, held, med, large, small = universe, [], None, None, None
    else:
        if name == "chix":
            at = pd.read_csv(ATLAS_VENUES)
            at = at[(at.venue == "chix") & at.date.isin(train_days) & at.symbol.isin(universe)]
        else:
            at = pd.read_csv(root / "data" / "atlas_train.csv")
            at["symbol"] = at.symbol.astype(str)
            # A11: a stock enters only with >= 1 visible execution on every training and validation day
            need = set(train_days + val_days)
            ok = []
            for s in universe:
                g = at[at.symbol == s]
                have = set(g[(g.n_exec_visible.fillna(0) > 0)].date.astype(str))
                if need <= have:
                    ok.append(s)
                else:
                    note[s] = sorted(need - have)
            universe = ok
            at = at[at.date.isin(train_days) & at.symbol.isin(universe)]
        med = at.groupby("symbol")["spread_ticks_med"].median()
        miss = [s for s in universe if s not in med.index]
        assert not miss, f"no tick statistic for {miss}"
        train, held, large, small = draw_roles(universe, med)
    cfg = yaml.safe_load(open(F / "configs" / "base.yaml"))
    cfg["data"].update({"lobster_date": f"{spec['days'][0][0]}..{spec['days'][-1][0]}", "assets": sorted(universe),
                        "train_assets": train, "heldout_assets": held, "untouched_assets": [], "days": days,
                        "itch_dir": spec["itch_dir"]})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    cfg["v2"] = {"seed_roles": SEED, "a11_dataset": name}
    if med is not None:
        cfg["v2"].update({"median_spread_train_days": {s: float(med[s]) for s in universe}, "large_tick": large,
                          "small_tick": small})
    cfg["v2_markets"] = {}
    if days_only:
        cfg["v2"]["provisional"] = True
    with open(root / "configs" / "base.yaml", "w") as f:
        f.write(f"# BRACE A11 ({name}) base configuration, written by scripts/a11_make_config.py from the main study's "
                f"configs/base.yaml (configs/v2_prereg.yaml A11). Do not edit by hand.\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)
    roles = {"dataset": name, "seed": SEED, "provisional": days_only, "universe": sorted(universe), "train": train,
             "heldout": held, "large_tick": large, "small_tick": small,
             "median_spread_ticks_train_days": None if med is None else {s: float(med[s]) for s in universe},
             "excluded_missing_days": note}
    json.dump(roles, open(root / "docs" / "stock_roles.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in roles.items() if k != "median_spread_ticks_train_days"}, indent=1))
    print("splits:", cfg["data"]["splits"])


if __name__ == "__main__":
    main()
