"""BRACE v2 extra test markets (docs/DESIGN.md 3): evaluation-only queue-reactive simulators, built by the same v2
procedure (per-day normalisation, tables of the period, price-move parameters fitted to the period's volatility).

  untouched : the 4 untouched Nasdaq stocks (events already built in the main folder) -> sim_params_untouched_{test,oot}.pt
  iex       : IEX DEEP+ books of the universe stocks (IEX lists FB as META) on the test / later-test days
              -> sim_params_iex_{test,oot}.pt
  chix      : Nasdaq Canada CHI-X, 21 stocks, September 2020: first 10 days for the constants, last 12 = test
              -> sim_params_chix_test.pt
  crypto    : 4 Tardis venues x BTC / ETH / SOL, first day of each month Jun-Nov 2026 -> sim_params_crypto_test.pt

  python -I scripts/v2_market.py data MARKET TICKER     (one ticker's events, CPU; market sub-folder markets/MARKET)
  python -I scripts/v2_market.py calib MARKET            (tables + price-move fit, GPU; params into the main folder)
No policy is ever trained or selected on these markets.
"""
import copy
import os
import sys
from dataclasses import asdict
from pathlib import Path

F = Path(__file__).resolve().parents[1]
MARKETS = {
    "iex": {"itch_dir": "/wd/users/s24124/BRACE/data/iex/lobster",
            "assets": ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA",
                       "PEP", "PYPL", "QCOM", "TSLA"],
            "days": [("2025-12-01", "train"), ("2025-12-03", "train"), ("2025-12-04", "train"), ("2025-12-05", "train"),
                     ("2025-12-08", "test"), ("2025-12-09", "test"), ("2025-12-10", "test"), ("2025-12-11", "test"),
                     ("2025-12-12", "test"), ("2026-05-15", "oot"), ("2026-05-18", "oot"), ("2026-06-12", "oot")],
            "splits": ["test", "oot"]},
    "chix": {"itch_dir": "/wd/users/s24124/BRACE/data/chix/lobster",
             "assets": ["ABX", "BAM-A", "BCE", "BMO", "BNS", "CM", "CNQ", "CNR", "CP", "ENB", "FTS", "MFC", "PPL", "RY",
                        "SHOP", "SLF", "SU", "T", "TD", "TRP", "XIU"],
             "days": [(d, "train") for d in ["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03", "2020-09-04",
                                             "2020-09-08", "2020-09-09", "2020-09-10", "2020-09-11", "2020-09-14"]]
             + [(d, "test") for d in ["2020-09-15", "2020-09-16", "2020-09-17", "2020-09-18", "2020-09-21",
                                      "2020-09-22", "2020-09-23", "2020-09-24", "2020-09-25", "2020-09-28",
                                      "2020-09-29", "2020-09-30"]],
             "splits": ["test"]},
    # crypto venues from Tardis.dev (brace.data.tardis_v2): Coinbase spot, Binance USD-M futures, Binance spot,
    # Deribit perpetuals; first day of each month, Jun-Nov 2026 = test (Apr-May 2026 for the constants)
    "crypto": {"assets": [f"{v}-{c}" for v in ("CB", "BF", "BN", "DB") for c in ("BTC", "ETH", "SOL")],
               "splits": ["test"]},
    # standard benchmark (amendment A6): the free LOBSTER sample day, 2012-06-21, 10 levels (data/raw/lobster of the
    # original BRACE folder, read by the v1 reader brace.data.lobster.process_asset); the whole 9:45-15:45 window is
    # its single evaluation split, constants of that day
    "lob12": {"assets": ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"], "splits": ["test"],
              "raw": "/wd/users/s24124/BRACE/data/raw/lobster"},
    # amendment A9a: forty more held-out Nasdaq stocks (configs/base.yaml v2_markets.ho40, scripts/a9_select_ho40.py),
    # books rebuilt by scripts/a9_itch_convert.sh; the test and later-test days, constants of each period (as the
    # untouched stocks)
    "ho40": {"itch_dir": str(F / "markets" / "ho40" / "data" / "lobster"), "assets": None,
             "days": [(d, "test") for d in ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12"]]
             + [(d, "oot") for d in ["2026-05-15", "2026-05-18", "2026-06-12"]],
             "splits": ["test", "oot"]},
}


def _ho40_assets():
    import yaml
    return list(yaml.safe_load(open(F / "configs" / "base.yaml")).get("v2_markets", {}).get("ho40") or [])


MARKETS["ho40"]["assets"] = _ho40_assets()


def market_cfg(main_cfg, m):
    from brace.data.itch import splits_from_days
    spec = dict(MARKETS[m])
    if m == "ho40":
        spec["assets"] = list(main_cfg["v2_markets"]["ho40"])
    cfg = copy.deepcopy(main_cfg)
    if m == "crypto":
        cfg["data"].update({"assets": spec["assets"], "train_assets": spec["assets"], "heldout_assets": []})
        return cfg
    if m == "lob12":
        s = cfg["data"]["session"]
        win = [float(s["start"] + 60 * s["drop_open_min"]), float(s["end"] - 60 * s["drop_close_min"])]
        cfg["data"].update({"assets": spec["assets"], "train_assets": spec["assets"], "heldout_assets": [],
                            "lobster_date": "2012-06-21", "splits": {"train": win, "val": [0.0, 0.0], "test": [0.0, 0.0]}})
        return cfg
    cfg["data"].update({"itch_dir": spec["itch_dir"], "assets": spec["assets"], "train_assets": spec["assets"],
                        "heldout_assets": [], "days": [{"date": d, "split": s} for d, s in spec["days"]]})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    return cfg


def main():
    mode, m = sys.argv[1], sys.argv[2]
    if m != "untouched":
        os.environ["BRACE_ROOT"] = str(F / "markets" / m)
    sys.path.insert(0, str(F / "src"))
    import torch
    from brace.utils import common as C
    for d in ("logs", "results", "data/processed"):
        (C.ROOT / d).mkdir(parents=True, exist_ok=True)
    import yaml
    main_cfg = yaml.safe_load(open(F / "configs" / "base.yaml"))
    cfg = main_cfg if m == "untouched" else market_cfg(main_cfg, m)
    if mode == "data":
        from brace.data.itch import process_asset
        tk = sys.argv[3]
        C.DATA_PROC.mkdir(parents=True, exist_ok=True)
        p, mp = C.DATA_PROC / f"events_{tk}.parquet", C.DATA_PROC / f"meta_{tk}.json"
        if p.exists() and mp.exists():
            print(f"{m} {tk}: cached"); return
        if m == "crypto":
            from brace.data.tardis_v2 import process_crypto_asset
            r = process_crypto_asset(tk, cfg)
        elif m == "lob12":
            # v1 reader (one LOBSTER sample day); the window is labelled 'train' there (its constants come from it),
            # relabelled 'test' (the only split here), plus the v2 per-day columns (one day: the day's own constants)
            import numpy as np
            raw = C.DATA_RAW / "lobster"
            if not raw.exists():
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.symlink_to(MARKETS[m]["raw"])
            from brace.data.lobster import process_asset as process_lobster_day
            r = process_lobster_day(tk, cfg)
            ev = r["events"]
            ev["split"] = np.where(ev["split"].values == "train", "test", "none")
            ev["day"] = 0
            ev["w_d"] = np.int32(r["meta"].w)
            ev["aes_d"] = np.float32(r["meta"].aes)
        else:
            r = process_asset(tk, cfg)
        cols = [c for c in r["events"].columns if c != "grp"]
        tmp = p.with_suffix(".tmp.parquet")
        r["events"][cols].to_parquet(tmp, index=False)
        tmp.replace(p)
        C.save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
        print(f"V2_MARKET_DATA_DONE {m} {tk} {r['stats']['n_events_qr']} QR events")
        return
    # calib: tables of each evaluation split + price-move parameters (two rounds, fitted afresh: no training fit
    # exists for these assets), saved into the MAIN folder's data/processed
    from brace.calib import fit as F_
    assets = cfg["data"]["untouched_assets"] if m == "untouched" else cfg["data"]["assets"]
    splits = ["test", "oot"] if m == "untouched" else MARKETS[m]["splits"]
    if mode == "fitpart":
        # 2026-11-19 (A9a, forty stocks): the price-move fit is per asset (brace.calib.fit.fit_theta), so it can run in
        # parallel on asset groups: fitpart <m> <split> <k> <n> fits assets k, k+n, ... and caches them in
        # results/calibration/theta_fit_<m>_<split>_p<k>of<n>.json; fitmerge joins the groups into the cache of the whole
        # split, which 'fit' then applies (same function, same settings, same result as one sequential fit)
        sp, k, n = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        d = torch.load(C.DATA_PROC / f"tables_{m}_{sp}.pt", weights_only=False)
        tab, ex = d["tables"], d["extras"]
        sub = tab.subset(list(range(k, len(tab.names), n)))
        F_.fit_theta(sub, ex, cfg, dev="cuda", rounds=2, cache_name=f"{m}_{sp}_p{k}of{n}")
        print(f"V2_MARKET_FITPART_DONE {m} {sp} {k}/{n}: {sub.names}", flush=True)
        return
    if mode == "fitmerge":
        import json
        cal = C.RESULTS / "calibration"
        for sp in splits:
            names = torch.load(C.DATA_PROC / f"tables_{m}_{sp}.pt", weights_only=False)["tables"].names
            merged = {}
            for p in sorted(cal.glob(f"theta_fit_{m}_{sp}_p*of*.json")):
                merged.update(json.load(open(p)))
            miss = [t for t in names if t not in merged]
            if miss:
                sys.exit(f"{m} {sp}: no fit for {miss}")
            json.dump({t: merged[t] for t in names}, open(cal / f"theta_fit_{m}_{sp}.json", "w"), indent=1)
            print(f"merged theta_fit_{m}_{sp}.json ({len(names)} assets)", flush=True)
        return
    if mode in ("tables", "fit"):
        # calib in two stages, for markets whose busiest assets need more host memory to tabulate than the DGX slice
        # job has (crypto: up to 59 million test-split rows per asset, ~40 GB peak; the job has 48 GB shared with other
        # steps): 'tables' on a large-memory CPU node, then 'fit' on the GPU. Same functions on the same inputs as calib.
        for sp in splits:
            tp = C.DATA_PROC / f"tables_{m}_{sp}.pt"
            out = F / "data" / "processed" / f"sim_params_{m}_{sp}.pt"
            if mode == "tables":
                if not tp.exists():
                    tab, ex = F_.build_tables(cfg, split=sp, assets=assets)
                    tmp = tp.with_suffix(".tmp")
                    torch.save({"tables": tab, "extras": ex}, tmp)
                    tmp.replace(tp)
                    print(f"saved {tp.name}: {tab.names}", flush=True)
            elif not out.exists():
                d = torch.load(tp, weights_only=False)
                tab, ex = d["tables"], d["extras"]
                F_.fit_theta(tab, ex, cfg, dev="cuda", rounds=2, cache_name=f"{m}_{sp}")
                torch.save({"tables": tab}, out)
                print(f"saved {out.name}: {tab.names}", flush=True)
        print(f"V2_MARKET_{mode.upper()}_DONE {m}", flush=True)
        return
    for sp in splits:
        out = F / "data" / "processed" / f"sim_params_{m}_{sp}.pt"
        if out.exists():
            continue
        tab, ex = F_.build_tables(cfg, split=sp, assets=assets)
        rep = F_.fit_theta(tab, ex, cfg, dev="cuda", rounds=2, cache_name=f"{m}_{sp}")
        torch.save({"tables": tab}, out)
        print(f"saved {out.name}: {tab.names}", flush=True)
    print(f"V2_MARKET_CALIB_DONE {m}", flush=True)


if __name__ == "__main__":
    main()
