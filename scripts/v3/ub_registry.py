"""UrgencyBench v1 (PLAN_V6_benchmark.md): the task registry. One place for venues, assets, days, draws and folders.

A task = venue x assets x test days. Every task is replayed on ten recorded levels per side, the study's extrapolation rule
beyond them and refill half-life h (primary: h = 0, selling), with three draws of 4,096 orders of the registered sampler.
"""
import os
from pathlib import Path

V3 = Path("/wd/users/s24124/brace_v3")
F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
DATA = Path("/wd/users/s24124/BRACE/data")

STUDY16 = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
           "QCOM", "TSLA"]
NASDAQ16 = [("FB" if t == "META" else t) for t in STUDY16]          # ITCH: Meta Platforms = asset FB (symbol_on)
HO40 = ['ADI', 'AMAT', 'APLD', 'APP', 'BKR', 'CIFR', 'COIN', 'CORZ', 'CRWV', 'DKNG', 'DXCM', 'FISV', 'FTNT', 'GILD',
        'HOOD', 'LRCX', 'LULU', 'LYFT', 'MCHP', 'MRNA', 'MRVL', 'MSTR', 'NTNX', 'ON', 'OPEN', 'ORLY', 'PANW', 'PLTR',
        'RIVN', 'SHOP', 'SMCI', 'SNDK', 'SOFI', 'STNE', 'TMC', 'TXN', 'UPST', 'WBD', 'WDC', 'ZS']
CHIX21 = ["ABX", "BAM-A", "BCE", "BMO", "BNS", "CM", "CNQ", "CNR", "CP", "ENB", "FTS", "MFC", "PPL", "RY", "SHOP",
          "SLF", "SU", "T", "TD", "TRP", "XIU"]
CRYPTO8 = ["BF-BTC", "BF-ETH", "BF-SOL", "BN-BTC", "BN-ETH", "BN-SOL", "DB-BTC", "DB-ETH"]   # PLAN_V6_amend1: w = 1
DAYS9 = ["2018-12-28", "2019-01-30", "2019-03-27", "2019-05-30", "2019-07-30", "2019-08-30", "2019-10-30", "2019-12-30",
         "2020-01-30"]
DAYS_HO = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12", "2026-05-15", "2026-05-18", "2026-06-12"]
DAYS_CX = ["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03", "2020-09-04", "2020-09-08", "2020-09-09",
           "2020-09-10", "2020-09-11", "2020-09-14", "2020-09-15", "2020-09-16", "2020-09-17", "2020-09-18",
           "2020-09-21", "2020-09-22", "2020-09-23", "2020-09-24", "2020-09-25", "2020-09-28", "2020-09-29", "2020-09-30"]

# equity venues built by ub_build.py (ITCH-style lob10 books, brace.data.itch reader)
VENUES = {
    "ho40": {"lob": F / "markets/ho40/data/lobster", "assets": HO40, "days": DAYS_HO, "early_close": []},
    "bx": {"lob": DATA / "itch_bx/lobster", "assets": NASDAQ16, "days": DAYS9, "early_close": []},
    "psx": {"lob": DATA / "itch_psx/lobster", "assets": NASDAQ16, "days": DAYS9, "early_close": []},
    "chix": {"lob": DATA / "chix/lobster", "assets": CHIX21, "days": DAYS_CX, "early_close": []},
}
VENUES["crypto"] = {"assets": CRYPTO8, "days": ["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01",
                                                "2026-11-01"], "split": "test",           # built by ub_crypto.py
                    "v2_events": F / "markets/crypto/data/processed"}
for k, v in VENUES.items():
    v.update(root=V3 / f"roots/{k}_v6", market=f"{k}v6", deep=V3 / f"roots/{k}_deep")
    v.setdefault("split", "oot")


TASKS = {
    "IEX-25": {"venue": "IEX", "root": V3 / "roots/u25_v3", "deep": V3 / "roots/u25_deep", "assets": STUDY16,
               "days": 97, "draws": {d: V3 / f"tasks/v4c_{d}_spec.json" for d in ("rp_u25", "rp_u25b", "rp_u25c")},
               "reuse": V3 / "out/V4C", "overlap": None},
    "IEX-26": {"venue": "IEX", "root": V3 / "roots/fresh_v3", "deep": V3 / "roots/fresh_deep", "assets": STUDY16,
               "days": 107, "draws": {d: A13 / f"tasks/{d}_spec.json" for d in ("rp_fresh2", "rp_fresh3", "rp_fresh4")},
               "reuse": V3 / "out/V4B", "overlap": None},
    "NQ": {"venue": "Nasdaq", "root": V3 / "roots/nq_v5", "deep": V3 / "roots/nq_deep", "assets": NASDAQ16, "days": 19,
           "draws": {d: V3 / f"tasks/v5_{d}_spec.json" for d in ("rp_nq", "rp_nqb", "rp_nqc")},
           "reuse": V3 / "out/V5/a14", "overlap": "main-study Nasdaq training/validation dates (11 of 19 days)"},
    "NQ-HO40": {"venue": "Nasdaq", "key": "ho40", "assets": HO40, "days": len(DAYS_HO), "seeds": (71001, 71002, 71003),
                "prefix": "ho", "overlap": None},
    "BX": {"venue": "Nasdaq BX", "key": "bx", "assets": NASDAQ16, "days": len(DAYS9), "seeds": (72001, 72002, 72003),
           "prefix": "bx", "overlap": "same dates as main-study Nasdaq training days"},
    "PSX": {"venue": "Nasdaq PSX", "key": "psx", "assets": NASDAQ16, "days": len(DAYS9), "seeds": (73001, 73002, 73003),
            "prefix": "psx", "overlap": "same dates as main-study Nasdaq training days"},
    "CHIX": {"venue": "CHI-X Canada", "key": "chix", "assets": CHIX21, "days": len(DAYS_CX), "seeds": (74001, 74002, 74003),
             "prefix": "cx", "overlap": None},
    "CRYPTO": {"venue": "crypto (Binance spot, Binance futures, Deribit)", "key": "crypto", "assets": CRYPTO8, "days": 6,
               "seeds": (75001, 75002, 75003),
               "prefix": "cr", "overlap": None},
}
for name, t in TASKS.items():
    if "key" in t:
        k = t["key"]
        t["root"] = V3 / f"roots/{k}_v6"
        t["deep"] = V3 / f"roots/{k}_deep"
        t["market"] = f"{k}v6"
        t["draws"] = {f"rp_{t['prefix']}{s}": V3 / f"tasks/v6_rp_{t['prefix']}{s}_spec.json" for s in ("", "b", "c")}
        t["draw_seeds"] = dict(zip(t["draws"], t["seeds"]))
        t["reuse"] = None


def task_of_draw(draw):
    for name, t in TASKS.items():
        if draw in t["draws"] or draw.replace("_mbuy", "") in t["draws"]:
            return name, t
    raise KeyError(draw)


def out_dir(task, setting, draw):
    return V3 / "out/BENCH" / task / setting / draw


# Second home of runs that cannot be saved under out/BENCH while a GlusterFS brick is down (names that hash to it cannot
# be created); same layout, on the NFS home disk. Readers look in both (run_dirs); a run is the same in either.
FALLBACK = Path(os.environ.get("UB_FALLBACK", "/users/home/s24124/ub_fallback/BENCH"))


def fallback_dir(task, setting, draw):
    return FALLBACK / task / setting / draw


def run_dirs(task, setting, draw):
    return [out_dir(task, setting, draw), fallback_dir(task, setting, draw)]


def has_run(task, setting, draw, name):
    for d in run_dirs(task, setting, draw):
        try:
            if (d / f"{name}.parquet").exists():
                return True
        except OSError:
            pass
    return False
