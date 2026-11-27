"""v2: queue-reactive tables of single days (docs/DESIGN.md 2.2 and 3).
  * every TRAINING day -> data/processed/day_tables_train.pt  (list of (date, AssetTables)), used by stack_dr
  * every TEST and LATER-TEST day -> data/processed/sim_params_day_<date>.pt  ({"tables": ...}), the per-day
    evaluation sets v2_dayT_<date> / v2_dayH_<date> (queue-reactive family)
Each day's tables use that day's own constants (brace.calib.fit.split_constants 'day_<date>'); the price-move
parameters are refitted for the day with one round from the training fit, as for the period simulators."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from brace.calib import fit as F_  # noqa: E402
from brace.calib.pipeline import _train_theta  # noqa: E402
from brace.data.lobster import load_events, load_meta  # noqa: E402
from brace.utils.common import DATA_PROC, load_config  # noqa: E402

cfg = load_config()
assets = cfg["data"]["assets"]
days = cfg["data"]["days"]
idx = {d["date"]: i for i, d in enumerate(days)}


def day_tables(date):
    i = idx[date]
    evs = {}
    for tk in assets:
        ev, _, _ = load_events(tk, day=i)                      # only that day's rows
        ev["split"] = f"day_{date}"
        evs[tk] = ev
    orig = F_.load_events
    F_.load_events = lambda tk, **kw: (evs[tk], *load_meta(tk))
    try:
        tab, ex = F_.build_tables(cfg, split=f"day_{date}")
        rep = F_.fit_theta(tab, ex, cfg, dev="cuda", rounds=1, cache_name=f"day_{date}", fixed_from=_train_theta())
    finally:
        F_.load_events = orig
    print(f"day {date}: theta {[round(float(x), 3) for x in tab.theta]}", flush=True)
    return tab


def save_day(date):
    p = DATA_PROC / f"sim_params_day_{date}.pt"
    tmp = p.with_suffix(".tmp")                     # atomic: a parallel run (dates given) never sees a partial file
    torch.save({"tables": day_tables(date)}, tmp)
    tmp.replace(p)
    print(f"saved {p.name}", flush=True)


if len(sys.argv) > 1:                               # v2 (2026-11-18): given test / later-test dates only, in parallel
    for date in sys.argv[1:]:
        assert date in idx and days[idx[date]]["split"] in ("test", "oot"), date
        if not (DATA_PROC / f"sim_params_day_{date}.pt").exists():
            save_day(date)
    sys.exit(0)
out_tr = DATA_PROC / "day_tables_train.pt"
if not out_tr.exists():
    lst = [(d["date"], day_tables(d["date"])) for d in days if d["split"] == "train"]
    torch.save(lst, out_tr)
    print(f"saved {out_tr.name}: {len(lst)} days", flush=True)
for d in days:
    if d["split"] not in ("test", "oot"):
        continue
    p = DATA_PROC / f"sim_params_day_{d['date']}.pt"
    if p.exists():
        continue
    save_day(d["date"])
print("V2_DAY_TABLES_DONE", flush=True)
