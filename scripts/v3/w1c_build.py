"""v3 W1c (PLAN_V3_W1c.md): the data of the W1c training and validation days, by the pipeline of the fresh days
(review_A13 scripts/fresh_build.py, v3 deep_build.py / deep_windows.py / build_win.py), with new days and splits.

  BRACE_ROOT=$W/markets/MKT  python w1c_build.py days               -> $W/w1c_days.json (written once)
  BRACE_ROOT=$W/markets/MKT  python w1c_build.py data MKT TICKER    -> events_<TICKER>.parquet of market MKT
  BRACE_ROOT=$W/markets/MKT  python w1c_build.py tables MKT         -> $W/data/processed/sim_params_<MKT>_<split>.pt
  BRACE_ROOT=$W/markets/MKT  python w1c_build.py deep MKT TICKER    -> $W/deep/MKT/deep_<TICKER>.npz (+ gate G1)
  BRACE_ROOT=$W              python w1c_build.py win NAME           -> $W/results/replay_windows/<NAME>_<B>.npz and
                                                                        $W/deep/deepwin_<NAME>_<B>.npz (+ gate)
  MKT: iexw1ca / iexw1cb (the first and second half of the training days, split train; PLAN_V3_W1c_amend1.md) or
  iexw1cv (the validation days, split val).
  NAME: dv_val (2,048 validation windows, drawn like the registered sets) or dv_tr0..dv_tr3 (8,192 training windows
  each, 8 sets of 1,024 with one horizon per set: 3 minutes for even sets, 6 minutes for odd sets; dv_tr0-1 from
  iexw1ca, dv_tr2-3 from iexw1cb).
$W = brace_v3/roots/w1c. No test day is in either range (PLAN_V3_W1c.md, Data).
"""
import copy
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
W = Path("/wd/users/s24124/brace_v3/roots/w1c")
DEEP = W / "deep"
LOB = Path("/wd/users/s24124/BRACE/data/iex/lobster")
ASSETS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
          "QCOM", "TSLA"]
RANGES = {"train": ("2025-12-15", "2026-05-14"), "val": ("2026-05-19", "2026-06-11")}
EXCLUDE = {"2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12", "2026-05-15", "2026-05-18",
           "2026-06-12", "2025-11-14", "2025-11-28"}                 # the study's test and validation days
DAYS_JSON = W / "w1c_days.json"
MARKETS = {"iexw1ca": "train", "iexw1cb": "train", "iexw1cv": "val"}
SETS = {"dv_val": {"market": "iexw1cv", "split": "val", "seed": 3917, "B": 2048},
        **{f"dv_tr{c}": {"market": "iexw1ca" if c < 2 else "iexw1cb", "split": "train", "seed": 41000 + c, "B": 8192}
           for c in range(4)}}
SET_B = 1024                                                          # episodes per training set (one PPO batch)


def candidate_days(lo, hi):
    per = {}
    for t in ASSETS:
        for p in LOB.glob(f"{t}_20*_lob10.npz"):
            d = p.name.split("_")[1]
            if lo <= d <= hi and d not in EXCLUDE:
                per.setdefault(d, set()).add(t)
    return sorted(d for d, s in per.items() if len(s) == len(ASSETS))


def market_days(days, mkt):
    """amend 1: the training days in two consecutive halves (first ceil(n / 2) days: iexw1ca), validation iexw1cv."""
    tr = days["train"]
    h = (len(tr) + 1) // 2
    return {"iexw1ca": tr[:h], "iexw1cb": tr[h:], "iexw1cv": days["val"]}[mkt]


def mk_dir(mkt):
    return W / "markets" / mkt / "data" / "processed"


def market_cfg(days, mkt):
    import yaml
    from brace.data.itch import splits_from_days
    cfg = copy.deepcopy(yaml.safe_load(open(F / "configs" / "base.yaml")))
    cfg["data"].update({"itch_dir": str(LOB), "assets": ASSETS, "train_assets": ASSETS, "heldout_assets": [],
                        "days": [{"date": d, "split": MARKETS[mkt]} for d in market_days(days, mkt)]})
    cfg["data"]["splits"] = {k: [float(v[0]), float(v[1])] for k, v in splits_from_days(cfg["data"]).items()}
    return cfg


def process_asset_lowmem(ticker, cfg, out_parquet):
    """brace.data.itch.process_asset with one day in memory (the original holds every day and then a concatenated copy:
    ~215 GB for INTC over 107 days). Pass 1 is the original's. In pass 2 every derived column of a day is computed on
    that day's rows: tix, su, sbin, usize, n*, np* are elementwise in the row and its day's aes_d, so the values are the
    original's. Each day is appended to the parquet file as its own row groups (same columns, same order), and the counts
    of the meta are accumulated. Checked against process_asset (mode checkpa)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from brace.data import itch as I
    dcfg = cfg["data"]
    K, tick = dcfg["K"], dcfg["tick"]
    t_lo, _ = I.session_window(dcfg)
    days = dcfg["days"]
    offs = I.day_offsets(dcfg)
    per_day = {}
    for d in days:
        try:
            m, ob = I.read_day(ticker, d["date"], dcfg)
        except FileNotFoundError:
            continue
        keep, _, _ = I._keep_mask(m, ob, dcfg, d)
        med = float(np.median(((ob[:, 0] - ob[:, 2]) / 1e4 / tick)[keep]))
        large = med <= dcfg["large_tick_threshold"]
        w = 1 if large else int(round(med))
        per_day[d["date"]] = {"median_spread_ticks": med, "large_tick": bool(large), "w": w,
                              "eta": 0.5 if large else max(0.5, dcfg["hysteresis_frac"] * w)}
    stats, by_day = {"days": {}}, {}
    n_tot = n_qr = n_h = n_gap = n_out = 0
    qr_split = {}
    writer, schema, cols = None, None, None
    tmp = Path(str(out_parquet) + f".{os.getpid()}.tmp")
    try:
        for i, (d, (off, ln)) in enumerate(zip(days, offs)):
            try:
                m, ob = I.read_day(ticker, d["date"], dcfg)
            except FileNotFoundError:
                assert d["split"] not in ("train", "val", "test"), f"{ticker} {d['date']}: book file missing"
                stats.setdefault("missing_days", []).append(d["date"])
                continue
            ps = per_day[d["date"]]
            ev, st, day = I.day_events(m, ob, dcfg, ps["w"], ps["eta"], d)
            ev["t"] = ev["t"] - t_lo + t_lo + off
            ev["split"] = d["split"]
            ev["day"] = i
            core = ev[ev.in_window & ev.kind.isin(["L", "C", "M"])]
            aes_d = float(core["size"].mean())
            ev["aes_d"] = np.float32(aes_d)
            ev["w_d"] = np.int32(ps["w"])
            n_qr_day = int(len(core))
            by_day[d["date"]] = {"split": d["split"], "index": i, "aes": aes_d, "price": day["price"],
                                 "volume_units": day["volume"] / aes_d, "volume": day["volume"], "sigma_d": day["sigma_d"],
                                 "tick_bps": 1e4 * tick * ps["w"] / day["price"], "w": ps["w"], "seconds": ln,
                                 "events_per_sec": n_qr_day / ln, "median_spread_ticks": ps["median_spread_ticks"],
                                 "large_tick": ps["large_tick"], "eta": ps["eta"]}
            stats["days"][d["date"]] = {**st, **day, "split": d["split"], "n_events": int(len(ev)), "aes": aes_d}
            ev = ev.reset_index(drop=True)
            tix = np.full(len(ev), -1, dtype=np.int64)
            for kd in ("L", "C"):
                for sd in ("bid", "ask"):
                    for lv in range(1, K + 1):
                        mask = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                        tix[mask.values] = I.type_index(kd, sd, lv, K)
            tix[((ev.kind == "M") & (ev.side == "bid")).values] = I.type_index("M", "bid", 1, K)
            tix[((ev.kind == "M") & (ev.side == "ask")).values] = I.type_index("M", "ask", 1, K)
            ev["tix"] = tix
            a = ev["aes_d"].values.astype(np.float64)
            ev["su"] = np.clip(ev["size"].values / a, 1e-3, I.SIZE_EDGES[-1]).astype(np.float32)
            ev["sbin"] = np.clip(np.searchsorted(I.SIZE_EDGES, ev["su"].values, side="right") - 1, 0, len(I.SIZE_EDGES) - 2)
            ev["usize"] = ev["su"]
            for j in range(2 * K):
                for src, dst in ((f"q{j}", f"n{j}"), (f"qp{j}", f"np{j}")):
                    x = ev[src].values
                    ev[dst] = np.where(x > 0, np.maximum(1, np.round(x / a)), 0).astype(np.int64)
            n_tot += len(ev)
            n_qr += int((tix >= 0).sum())
            n_h += int((ev.kind == "H").sum())
            n_gap += int(ev.gap.sum())
            n_out += int((~ev.in_window).sum())
            qr_split[d["split"]] = qr_split.get(d["split"], 0) + int((tix >= 0).sum())
            if cols is None:
                cols = [c for c in ev.columns if c != "grp"]
            assert [c for c in ev.columns if c != "grp"] == cols, (ticker, d["date"], "columns differ")
            tb = pa.Table.from_pandas(ev[cols], preserve_index=False)
            if writer is None:
                schema = tb.schema
                writer = pq.ParquetWriter(tmp, schema)
            assert tb.schema.equals(schema, check_metadata=False), (ticker, d["date"], tb.schema, schema)
            writer.write_table(tb)
            print(f"{ticker} {d['date']} [{d['split']}]: {len(ev)} events, aes {aes_d:.1f}, w {ps['w']}", flush=True)
            del ev, core, m, ob, tb
        writer.close()
        writer = None
        tmp.replace(out_parquet)
    finally:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
    by_split = {}
    for spl in dict.fromkeys(d["split"] for d in days):
        dd = [v for v in by_day.values() if v["split"] == spl]
        if not dd:
            continue
        secs = sum(v["seconds"] for v in dd)
        by_split[spl] = {"price": float(np.mean([v["price"] for v in dd])),
                         "tick_bps": float(np.mean([v["tick_bps"] for v in dd])),
                         "w": int(np.median([v["w"] for v in dd])),
                         "median_spread_ticks": float(np.median([v["median_spread_ticks"] for v in dd])),
                         "large_tick": bool(np.mean([v["large_tick"] for v in dd]) >= 0.5),
                         "aes": float(np.mean([v["aes"] for v in dd])),
                         "daily_volume_units": float(np.mean([v["volume_units"] for v in dd])),
                         "sigma_d": float(np.sqrt(np.mean([v["sigma_d"] ** 2 for v in dd]))),
                         "events_per_sec": float(np.int64(qr_split.get(spl, 0)) / secs),
                         "days": [k for k, v in by_day.items() if v["split"] == spl]}
    msp = "train" if "train" in by_split else next(iter(by_split))
    tr = by_split[msp]
    meta = I.AssetMeta(ticker=ticker, date="+".join(d["date"] for d in days if d["split"] == msp), tick=tick,
                       w=tr["w"], price=tr["price"], tick_bps=tr["tick_bps"], median_spread_ticks=tr["median_spread_ticks"],
                       large_tick=tr["large_tick"], aes=tr["aes"], daily_volume=tr["daily_volume_units"] * tr["aes"],
                       sigma_d=tr["sigma_d"], events_per_sec=tr["events_per_sec"])
    stats.update({"n_events_qr": int(n_qr), "n_events_total": int(n_tot),
                  "share_hidden": float(n_h / n_tot), "share_gap": float(n_gap / n_tot),
                  "share_out_window": float(n_out / n_tot),
                  "normalisation": "v2: coarse tick w and sizes (aes_d) per day; split constants = day averages", "by_split": by_split, "by_day": by_day,
                  "source": "Nasdaq TotalView-ITCH sample days, books rebuilt by tools/itch_to_lobster.py"})
    return {"meta": meta, "stats": stats}


def spec_of(name):
    s = SETS[name]
    return {"replay": True, "name": name, "market": s["market"], "split": s["split"], "params": f"{s['market']}_{s['split']}",
            "assets": ASSETS, "family": "replay", "seed": s["seed"]}


def horizons_of(name, cfg):
    """Per-episode horizons: dv_val as cached_windows (episode_draws); training chunks one horizon per set of 1,024."""
    import torch
    from brace.exp.common import episode_draws
    s = SETS[name]
    if s["split"] == "val":
        T, _, _ = episode_draws(cfg, s["B"], s["seed"])
        return T
    hs = [60.0 * h for h in cfg["execution"]["horizons_min"]]          # [180, 360]
    return torch.tensor([hs[(b // SET_B) % len(hs)] for b in range(s["B"])])


def main():
    mode = sys.argv[1]
    if mode == "days":
        if DAYS_JSON.exists():
            print("exists:", DAYS_JSON)
            return
        out = {"rule": "median last book time over the 16 stocks >= 57000 s", "ranges": RANGES,
               "excluded": sorted(EXCLUDE)}
        for s, (lo, hi) in RANGES.items():
            kept, dropped = [], {}
            for d in candidate_days(lo, hi):
                med = float(np.median([float(np.load(LOB / f"{t}_{d}_lob10.npz")["time"][-1]) for t in ASSETS]))
                (kept.append(d) if med >= 57000.0 else dropped.__setitem__(d, med))
            out[s], out[f"dropped_{s}"] = kept, dropped
            print(f"{s}: {len(kept)} days kept, dropped {dropped}", flush=True)
        DAYS_JSON.write_text(json.dumps(out, indent=1))
        return
    from brace.utils import common as C
    days = json.load(open(DAYS_JSON))
    if mode == "data":
        mkt, tk = sys.argv[2], sys.argv[3]
        cfg = market_cfg(days, mkt)
        assert C.DATA_PROC == mk_dir(mkt).resolve(), (C.DATA_PROC, mkt)
        C.DATA_PROC.mkdir(parents=True, exist_ok=True)
        p, mp = C.DATA_PROC / f"events_{tk}.parquet", C.DATA_PROC / f"meta_{tk}.json"
        if p.exists() and mp.exists():
            print(f"{tk}: cached")
            return
        r = process_asset_lowmem(tk, cfg, p)
        C.save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
        print(f"W1C_DATA_DONE {mkt} {tk} {r['stats'].get('n_events_qr')} QR events", flush=True)
        return
    if mode == "checkpa":                      # process_asset_lowmem vs process_asset, same market and stock
        import pyarrow.parquet as pq
        from brace.data.itch import process_asset
        mkt, tk = sys.argv[2], sys.argv[3]
        cfg = market_cfg(days, mkt)
        chk = W / "checkpa"
        chk.mkdir(exist_ok=True)
        r0 = process_asset(tk, cfg)
        cols = [c for c in r0["events"].columns if c != "grp"]
        r0["events"][cols].to_parquet(chk / f"orig_{mkt}_{tk}.parquet", index=False)
        r1 = process_asset_lowmem(tk, cfg, chk / f"low_{mkt}_{tk}.parquet")
        a = pq.read_table(chk / f"orig_{mkt}_{tk}.parquet")
        b = pq.read_table(chk / f"low_{mkt}_{tk}.parquet")
        same_tab = a.schema.equals(b.schema, check_metadata=False) and a.num_rows == b.num_rows and all(
            a.column(c).combine_chunks().equals(b.column(c).combine_chunks()) for c in a.column_names)
        ma = json.loads(json.dumps({"meta": asdict(r0["meta"]), "stats": r0["stats"]}, default=C._json_default))
        mb = json.loads(json.dumps({"meta": asdict(r1["meta"]), "stats": r1["stats"]}, default=C._json_default))
        res = {"rows": a.num_rows, "table_identical": bool(same_tab), "meta_identical": ma == mb,
               "pandas_identical": bool(a.to_pandas().equals(b.to_pandas()))}
        print(f"checkpa {mkt} {tk}: {res} -> {'IDENTICAL' if all(v for k, v in res.items() if k != 'rows') else 'DIFFERENT'}",
              flush=True)
        sys.exit(0 if all(v for k, v in res.items() if k != "rows") else 3)
    if mode == "tables":
        import torch
        from brace.calib import fit as F_
        mkt = sys.argv[2]
        cfg, split = market_cfg(days, mkt), MARKETS[mkt]
        assert C.DATA_PROC == mk_dir(mkt).resolve(), (C.DATA_PROC, mkt)
        out = W / "data" / "processed" / f"sim_params_{mkt}_{split}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        tab, _ = F_.build_tables(cfg, split=split, assets=ASSETS)
        torch.save({"tables": tab}, out)
        print(f"saved {out}: {tab.names}", flush=True)
        return
    if mode == "deep":
        from brace.v3.depth import build_deep_lowmem
        mkt, tk = sys.argv[2], sys.argv[3]
        cfg, D = market_cfg(days, mkt), DEEP / mkt
        D.mkdir(parents=True, exist_ok=True)
        p = D / f"deep_{tk}.npz"
        if p.exists():
            print(f"{tk}: exists")
            return
        r = build_deep_lowmem(tk, mk_dir(mkt) / f"events_{tk}.parquet", cfg, D)
        (D / f"deep_{tk}.json").write_text(json.dumps(r["gate"], indent=1))
        print(mkt, tk, r["gate"], flush=True)
        if not r["gate"]["pass"]:
            sys.exit(2)
        tmp = D / f".deep_{tk}.tmp.npz"
        np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
        tmp.replace(p)
        for k in ("dq", "dqp"):
            (D / f".deep_{tk}.{k}.npy").unlink(missing_ok=True)
        return
    if mode == "win":
        from build_win import episode_windows_gather
        from brace.replay.replay import BURN_IN
        from brace.utils.common import load_config
        from brace.v3.depth import deep_windows_lowmem
        name = sys.argv[2]
        spec, B = spec_of(name), SETS[name]["B"]
        rcfg = load_config()                                            # the root's (v2) config, as cached_windows
        p = C.RESULTS / "replay_windows" / f"{name}_{B}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if p.exists():
            z = np.load(p)
            win = {k: z[k] for k in z.files}
        else:
            T = horizons_of(name, rcfg)
            win = episode_windows_gather(spec, ASSETS, B, T, rcfg["data"]["K"], seed=spec["seed"] + 77)
            tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
            np.savez(tmp, **win)
            tmp.replace(p)
            print(f"wrote {p}: {int(win['meta'][:, 2].sum())} events, {time.time() - t0:.0f} s", flush=True)
        r = deep_windows_lowmem(spec, win, mk_dir(spec["market"]), DEEP / spec["market"], B, BURN_IN)
        (DEEP / f"deepwin_{name}_{B}.json").write_text(json.dumps(r["gate"], indent=1))
        print(name, r["gate"], flush=True)
        if not r["gate"]["pass"]:
            sys.exit(2)
        tmp = DEEP / f".deepwin_{name}_{B}.{os.getpid()}.npz"
        np.savez(tmp, qd=r["qd"], q0d=r["q0d"])
        tmp.replace(DEEP / f"deepwin_{name}_{B}.npz")
        print(f"deep windows {name}: {time.time() - t0:.0f} s", flush=True)
        return
    raise SystemExit(mode)


if __name__ == "__main__":
    main()
