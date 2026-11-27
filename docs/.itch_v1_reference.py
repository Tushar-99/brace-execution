"""Several trading days per asset, from the LOBSTER-format books rebuilt from Nasdaq ITCH (tools/itch_to_lobster.py).

Config (data section):
  itch_dir: directory of <TICKER>_<date>_lob<levels>.npz
  days:     list of {date: "2025-12-08", split: train | val | test | oot | ...}, in the order they are laid out

Each day is processed exactly as the single LOBSTER day in brace.data.lobster.process_asset (same filters, reference
price, queue binning and event classification). The kept window of every day (09:45-15:45) is then placed on one
continuous time axis, day after day without the overnight gap:
    t' = t - t_lo + t_lo + i * (t_hi - t_lo)          (i = position of the day in `days`)
so the rest of the pipeline, which splits by time interval, sees one long session whose splits are whole days
(`splits_from_days` gives the intervals). The one artificial book transition per day boundary is negligible next to
millions of events. Asset-level constants are estimated on the training days only: coarse tick w and hysteresis
(median spread), average event size; price, daily volume and daily volatility are per-day values averaged over the
training days.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from brace.data.lobster import AssetMeta, SIZE_EDGES, bin_book, compute_pref, type_index
from brace.utils.common import DATA_PROC, ROOT, get_logger, save_json

log = get_logger("data.itch")


def session_window(dcfg):
    sess = dcfg["session"]
    return sess["start"] + 60 * sess["drop_open_min"], sess["end"] - 60 * sess["drop_close_min"]


def splits_from_days(dcfg) -> dict:
    """Time intervals of every split on the continuous axis (days of one split must be adjacent in `days`)."""
    t_lo, t_hi = session_window(dcfg)
    D = t_hi - t_lo
    out = {}
    for i, d in enumerate(dcfg["days"]):
        lo, hi = t_lo + i * D, t_lo + (i + 1) * D
        if d["split"] in out:
            assert out[d["split"]][1] == lo, f"days of split {d['split']} are not adjacent"
            out[d["split"]][1] = hi
        else:
            out[d["split"]] = [lo, hi]
    return out


def read_day(ticker: str, date: str, dcfg):
    from pathlib import Path
    p = Path(dcfg["itch_dir"])
    p = p if p.is_absolute() else ROOT / p
    z = np.load(p / f"{ticker}_{date}_lob{dcfg['levels']}.npz")
    m = pd.DataFrame({"time": z["time"], "type": z["type"].astype(np.int64), "oid": z["oid"], "size": z["size"],
                      "price": z["price"], "dir": z["dir"].astype(np.int64)})
    return m, z["ob"].astype(np.float64)


def _keep_mask(m, ob, dcfg):
    t_lo, t_hi = session_window(dcfg)
    halt = m["type"].values == 7
    ap1, bp1 = ob[:, 0] / 1e4, ob[:, 2] / 1e4
    valid_book = (ob[:, 0] < 9e9) & (ob[:, 2] > -9e9) & (ap1 > bp1)   # drop crossed/locked
    keep = (m["time"].values >= t_lo) & (m["time"].values < t_hi) & valid_book & ~halt
    keep &= m["type"].values != 6                                      # cross trades
    return keep, halt, valid_book


def day_events(m, ob, dcfg, w: int, eta: float):
    """One day's events before splits and size normalisation: brace.data.lobster.process_asset, same steps."""
    K, levels, tick = dcfg["K"], dcfg["levels"], dcfg["tick"]
    t_lo, t_hi = session_window(dcfg)
    keep, halt, valid_book = _keep_mask(m, ob, dcfg)
    stats = {"n_messages": len(m), "n_in_window": int(((m.time >= t_lo) & (m.time < t_hi)).sum()),
             "n_crossed_or_locked": int((~valid_book).sum()), "n_halt": int(halt.sum()),
             "n_cross_trades": int((m["type"].values == 6).sum())}
    ob_prev = np.vstack([ob[:1], ob[:-1]])
    mid_prev = (ob_prev[:, 0] + ob_prev[:, 2]) / 2 / 1e4 / tick
    mid_post = (ob[:, 0] + ob[:, 2]) / 2 / 1e4 / tick
    sel = np.where(keep)[0]
    pref_post = compute_pref(mid_post[sel], w, eta)
    pref_pre = np.concatenate([[compute_pref(mid_prev[sel[:1]], w, eta)[0]], pref_post[:-1]])
    q_post = bin_book(ob[sel], pref_post, tick, w, K, levels)
    q_pre = bin_book(ob_prev[sel], pref_pre, tick, w, K, levels)
    mm = m.iloc[sel].reset_index(drop=True)
    typ = mm["type"].values
    price_t = mm["price"].values / 1e4 / tick
    dirn = mm["dir"].values
    size = mm["size"].values.astype(float)
    t = mm["time"].values
    is_bid = dirn == 1
    lvl = np.where(is_bid, np.floor((pref_pre - price_t) / w) + 1,
                   np.floor((price_t - pref_pre) / w) + 1).astype(np.int64)
    kind = np.full(len(mm), "", dtype=object)
    kind[typ == 1] = "L"
    kind[(typ == 2) | (typ == 3)] = "C"
    kind[typ == 4] = "M"
    kind[typ == 5] = "H"
    in_window = (lvl >= 1) & (lvl <= K)
    gap = (lvl <= 0)
    dpref = pref_post - pref_pre
    ev = pd.DataFrame({"t": t, "kind": kind, "side": np.where(is_bid, "bid", "ask"),
                       "level": lvl, "size": size, "in_window": in_window, "gap": gap,
                       "dpref": dpref, "pref_pre": pref_pre})
    for i in range(2 * K):
        ev[f"q{i}"] = q_pre[:, i]
        ev[f"qp{i}"] = q_post[:, i]
    is_m = (ev.kind.values == "M")
    grp_key = np.cumsum(~(is_m & np.r_[False, is_m[:-1]] & (np.r_[0, np.diff(t)] == 0)
                          & (ev.side.values == np.r_[ev.side.values[:1], ev.side.values[:-1]])))
    ev["grp"] = grp_key
    agg = {"t": "first", "kind": "first", "side": "first", "level": "min", "size": "sum",
           "in_window": "first", "gap": "first", "dpref": "sum", "pref_pre": "first"}
    for i in range(2 * K):
        agg[f"q{i}"] = "first"
        agg[f"qp{i}"] = "last"
    ev = ev.groupby("grp", sort=True).agg(agg).reset_index(drop=True)
    ev.loc[ev.kind == "M", "level"] = 1
    ev.loc[ev.kind == "M", "in_window"] = True
    # day-level quantities for the asset meta
    mid_d = (ob[:, 0] + ob[:, 2]) / 2 / 1e4
    keep_mid, tt = mid_d[keep], m["time"].values[keep]
    grid = np.arange(t_lo, t_hi + 1, 300)
    idx = np.searchsorted(tt, grid, side="right") - 1
    idx = idx[idx >= 0]
    lr = np.diff(np.log(keep_mid[idx]))
    day = {"sigma_d": float(np.sqrt(np.sum(lr ** 2) * (23400 / (t_hi - t_lo)))), "price": float(np.median(keep_mid)),
           "volume": float(m.loc[m["type"].isin([4, 5]), "size"].sum())}
    return ev, stats, day


def process_asset(ticker: str, cfg: dict) -> dict:
    dcfg = cfg["data"]
    K, tick = dcfg["K"], dcfg["tick"]
    t_lo, t_hi = session_window(dcfg)
    D = t_hi - t_lo
    days = dcfg["days"]
    # pass 1: coarse tick from the median spread of the training days
    sp = []
    for d in days:
        if d["split"] != "train":
            continue
        m, ob = read_day(ticker, d["date"], dcfg)
        keep, _, _ = _keep_mask(m, ob, dcfg)
        sp.append(((ob[:, 0] - ob[:, 2]) / 1e4 / tick)[keep])
    med_spread = float(np.median(np.concatenate(sp)))
    large = med_spread <= dcfg["large_tick_threshold"]
    w = 1 if large else int(round(med_spread))
    eta = 0.5 if large else max(0.5, dcfg["hysteresis_frac"] * w)
    # pass 2: events of every day on the continuous axis
    evs, stats, dstat = [], {"days": {}}, {}
    for i, d in enumerate(days):
        try:
            m, ob = read_day(ticker, d["date"], dcfg)
        except FileNotFoundError:
            assert d["split"] not in ("train", "val", "test"), f"{ticker} {d['date']}: book file missing"
            stats.setdefault("missing_days", []).append(d["date"])
            log.warning(f"{ticker} {d['date']} [{d['split']}]: book file missing, day skipped")
            continue
        ev, st, day = day_events(m, ob, dcfg, w, eta)
        ev["t"] = ev["t"] - t_lo + t_lo + i * D
        ev["split"] = d["split"]
        ev["day"] = i
        evs.append(ev)
        stats["days"][d["date"]] = {**st, **day, "split": d["split"], "n_events": int(len(ev))}
        dstat[d["date"]] = (d["split"], day)
        log.info(f"{ticker} {d['date']} [{d['split']}]: {len(ev)} events, price {day['price']:.2f}, sigma_d {day['sigma_d']:.4f}")
    ev = pd.concat(evs, ignore_index=True)
    tr = ev[(ev.split == "train") & ev.in_window & ev.kind.isin(["L", "C", "M"])]
    aes = float(tr["size"].mean())
    tix = np.full(len(ev), -1, dtype=np.int64)
    for kd in ("L", "C"):
        for sd in ("bid", "ask"):
            for lv in range(1, K + 1):
                mask = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                tix[mask.values] = type_index(kd, sd, lv, K)
    tix[((ev.kind == "M") & (ev.side == "bid")).values] = type_index("M", "bid", 1, K)
    tix[((ev.kind == "M") & (ev.side == "ask")).values] = type_index("M", "ask", 1, K)
    ev["tix"] = tix
    ev["su"] = np.clip(ev["size"].values / aes, 1e-3, SIZE_EDGES[-1]).astype(np.float32)
    ev["sbin"] = np.clip(np.searchsorted(SIZE_EDGES, ev["su"].values, side="right") - 1, 0, len(SIZE_EDGES) - 2)
    ev["usize"] = ev["su"]
    for i in range(2 * K):
        for src, dst in ((f"q{i}", f"n{i}"), (f"qp{i}", f"np{i}")):
            x = ev[src].values
            ev[dst] = np.where(x > 0, np.maximum(1, np.round(x / aes)), 0).astype(np.int64)
    trd = [v for s, v in dstat.values() if s == "train"]
    price = float(np.mean([v["price"] for v in trd]))
    n_tr = sum(1 for d in days if d["split"] == "train")
    meta = AssetMeta(ticker=ticker, date="+".join(d["date"] for d in days if d["split"] == "train"), tick=tick, w=w,
                     price=price, tick_bps=1e4 * tick * w / price, median_spread_ticks=med_spread,
                     large_tick=bool(large), aes=aes, daily_volume=float(np.mean([v["volume"] for v in trd])),
                     sigma_d=float(np.sqrt(np.mean([v["sigma_d"] ** 2 for v in trd]))),
                     events_per_sec=float(((ev.tix >= 0) & (ev.split == "train")).sum() / (n_tr * D)))
    stats.update({"n_events_qr": int((ev.tix >= 0).sum()), "n_events_total": int(len(ev)),
                  "share_hidden": float((ev.kind == "H").mean()), "share_gap": float(ev.gap.mean()),
                  "share_out_window": float((~ev.in_window).mean()), "eta_ticks": eta,
                  "source": "Nasdaq TotalView-ITCH sample days, books rebuilt by tools/itch_to_lobster.py"})
    return {"events": ev, "meta": meta, "stats": stats}


def build_all(cfg: dict) -> dict:
    out = {}
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    for tk in cfg["data"]["assets"]:
        p, mp = DATA_PROC / f"events_{tk}.parquet", DATA_PROC / f"meta_{tk}.json"
        if p.exists() and mp.exists():
            log.info(f"{tk}: cached")
            continue
        r = process_asset(tk, cfg)
        cols = [c for c in r["events"].columns if c != "grp"]
        r["events"][cols].to_parquet(p, index=False)
        save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
        log.info(f"{tk}: {r['stats']['n_events_qr']} QR events, meta={asdict(r['meta'])}")
        out[tk] = r
    return out
