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


def session_window(dcfg, day: dict | None = None):
    """Kept window of a day: session start + drop_open_min to session end - drop_close_min. A day may carry its own
    session end (v2: early closes, e.g. 2025-11-28 closes at 13:00 New York = 46800 s)."""
    sess = dcfg["session"]
    end = (day or {}).get("session_end", sess["end"])
    return sess["start"] + 60 * sess["drop_open_min"], end - 60 * sess["drop_close_min"]


def day_offsets(dcfg) -> list:
    """v2: start of every day on the continuous axis. Days are laid end to end by their own kept-window length, so an
    early close leaves no empty stretch on the axis: day i covers [t_lo + off_i, t_lo + off_i + len_i)."""
    off, out = 0.0, []
    for d in dcfg["days"]:
        lo, hi = session_window(dcfg, d)
        out.append((off, hi - lo))
        off += hi - lo
    return out


def splits_from_days(dcfg) -> dict:
    """Time intervals of every split on the continuous axis (days of one split must be adjacent in `days`)."""
    t_lo, _ = session_window(dcfg)
    out = {}
    for d, (off, ln) in zip(dcfg["days"], day_offsets(dcfg)):
        lo, hi = t_lo + off, t_lo + off + ln
        if d["split"] in out:
            assert abs(out[d["split"]][1] - lo) < 1e-6, f"days of split {d['split']} are not adjacent"
            out[d["split"]][1] = hi
        else:
            out[d["split"]] = [lo, hi]
    return out


# v2 fix (2026-11-18): Meta Platforms changed its Nasdaq symbol from FB to META on 2022-06-09. Before that date the
# symbol META belonged to another security (an ETF); after it, FB is another, nearly untraded security (about $42,
# 0-56 shares a day on the 2025 days). The asset FB is read under the symbol it traded under on each date.
SYMBOL_CHANGES = {"FB": ("2022-06-09", "META")}


def symbol_on(ticker: str, date: str) -> str:
    ch = SYMBOL_CHANGES.get(ticker)
    return ch[1] if ch and date >= ch[0] else ticker


def read_day(ticker: str, date: str, dcfg):
    from pathlib import Path
    p = Path(dcfg["itch_dir"])
    p = p if p.is_absolute() else ROOT / p
    z = np.load(p / f"{symbol_on(ticker, date)}_{date}_lob{dcfg['levels']}.npz")
    m = pd.DataFrame({"time": z["time"], "type": z["type"].astype(np.int64), "oid": z["oid"], "size": z["size"],
                      "price": z["price"], "dir": z["dir"].astype(np.int64)})
    return m, z["ob"].astype(np.float64)


def _keep_mask(m, ob, dcfg, day=None):
    t_lo, t_hi = session_window(dcfg, day)
    halt = m["type"].values == 7
    ap1, bp1 = ob[:, 0] / 1e4, ob[:, 2] / 1e4
    valid_book = (ob[:, 0] < 9e9) & (ob[:, 2] > -9e9) & (ap1 > bp1)   # drop crossed/locked
    keep = (m["time"].values >= t_lo) & (m["time"].values < t_hi) & valid_book & ~halt
    keep &= m["type"].values != 6                                      # cross trades
    return keep, halt, valid_book


def day_events(m, ob, dcfg, w: int, eta: float, day=None):
    """One day's events before splits and size normalisation: brace.data.lobster.process_asset, same steps."""
    K, levels, tick = dcfg["K"], dcfg["levels"], dcfg["tick"]
    t_lo, t_hi = session_window(dcfg, day)
    keep, halt, valid_book = _keep_mask(m, ob, dcfg, day)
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
    """v2 (BRACE_v2, docs/DESIGN.md section 2.1): constants per PERIOD, sizes normalised per DAY.

    The original builder estimated every asset constant on the training days. Over 2019-2026 several stocks split
    (AMZN and GOOG 20:1, NVDA, TSLA, AVGO) and liquidity changed, so training-day constants mis-describe later days.
    Here:
      * coarse tick w, hysteresis eta and the large-tick flag come from each day's own median spread, so one coarse
        tick is about one spread on every day (the cost unit, half a coarse tick, is then about half a spread, as the
        study defines it), whatever the price level or split history;
      * event sizes and queue sizes are normalised by the average event size (AES) of the event's own day
        (columns aes_d, w_d are stored with every event), the normalisation of Huang, Lehalle and Rosenbaum (2015)
        applied day by day;
      * price, tick in bps, daily volume (in AES units), daily volatility and event rate are stored per split
        (meta['by_split']) and per day (meta['by_day']); AssetMeta itself holds the training-split values.
    """
    dcfg = cfg["data"]
    K, tick = dcfg["K"], dcfg["tick"]
    t_lo, _ = session_window(dcfg)
    days = dcfg["days"]
    offs = day_offsets(dcfg)
    # pass 1 (v2): coarse tick, hysteresis and large-tick flag of every day from that day's median spread
    per_day = {}
    for d in days:
        try:
            m, ob = read_day(ticker, d["date"], dcfg)
        except FileNotFoundError:
            continue
        keep, _, _ = _keep_mask(m, ob, dcfg, d)
        med = float(np.median(((ob[:, 0] - ob[:, 2]) / 1e4 / tick)[keep]))
        large = med <= dcfg["large_tick_threshold"]
        w = 1 if large else int(round(med))
        per_day[d["date"]] = {"median_spread_ticks": med, "large_tick": bool(large), "w": w,
                              "eta": 0.5 if large else max(0.5, dcfg["hysteresis_frac"] * w)}
    # pass 2: events of every day on the continuous axis, sizes normalised by the day's own AES
    evs, stats, by_day = [], {"days": {}}, {}
    for i, (d, (off, ln)) in enumerate(zip(days, offs)):
        try:
            m, ob = read_day(ticker, d["date"], dcfg)
        except FileNotFoundError:
            assert d["split"] not in ("train", "val", "test"), f"{ticker} {d['date']}: book file missing"
            stats.setdefault("missing_days", []).append(d["date"])
            log.warning(f"{ticker} {d['date']} [{d['split']}]: book file missing, day skipped")
            continue
        ps = per_day[d["date"]]
        ev, st, day = day_events(m, ob, dcfg, ps["w"], ps["eta"], d)
        ev["t"] = ev["t"] - t_lo + t_lo + off
        ev["split"] = d["split"]
        ev["day"] = i
        core = ev[ev.in_window & ev.kind.isin(["L", "C", "M"])]
        aes_d = float(core["size"].mean())
        ev["aes_d"] = np.float32(aes_d)
        ev["w_d"] = np.int32(ps["w"])
        evs.append(ev)
        n_qr_day = int(len(core))
        by_day[d["date"]] = {"split": d["split"], "index": i, "aes": aes_d, "price": day["price"],
                             "volume_units": day["volume"] / aes_d, "volume": day["volume"], "sigma_d": day["sigma_d"],
                             "tick_bps": 1e4 * tick * ps["w"] / day["price"], "w": ps["w"], "seconds": ln,
                             "events_per_sec": n_qr_day / ln, "median_spread_ticks": ps["median_spread_ticks"],
                             "large_tick": ps["large_tick"], "eta": ps["eta"]}
        stats["days"][d["date"]] = {**st, **day, "split": d["split"], "n_events": int(len(ev)), "aes": aes_d}
        log.info(f"{ticker} {d['date']} [{d['split']}]: {len(ev)} events, price {day['price']:.2f}, "
                 f"sigma_d {day['sigma_d']:.4f}, aes {aes_d:.1f}, w {ps['w']}")
    ev = pd.concat(evs, ignore_index=True)
    tix = np.full(len(ev), -1, dtype=np.int64)
    for kd in ("L", "C"):
        for sd in ("bid", "ask"):
            for lv in range(1, K + 1):
                mask = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                tix[mask.values] = type_index(kd, sd, lv, K)
    tix[((ev.kind == "M") & (ev.side == "bid")).values] = type_index("M", "bid", 1, K)
    tix[((ev.kind == "M") & (ev.side == "ask")).values] = type_index("M", "ask", 1, K)
    ev["tix"] = tix
    a = ev["aes_d"].values.astype(np.float64)
    ev["su"] = np.clip(ev["size"].values / a, 1e-3, SIZE_EDGES[-1]).astype(np.float32)
    ev["sbin"] = np.clip(np.searchsorted(SIZE_EDGES, ev["su"].values, side="right") - 1, 0, len(SIZE_EDGES) - 2)
    ev["usize"] = ev["su"]
    for i in range(2 * K):
        for src, dst in ((f"q{i}", f"n{i}"), (f"qp{i}", f"np{i}")):
            x = ev[src].values
            ev[dst] = np.where(x > 0, np.maximum(1, np.round(x / a)), 0).astype(np.int64)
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
                         "events_per_sec": float(((ev.tix >= 0) & (ev.split == spl)).sum() / secs),
                         "days": [k for k, v in by_day.items() if v["split"] == spl]}
    # AssetMeta holds the training-split values; an evaluation-only market without a training split (amendment A9a,
    # markets/ho40: test and later-test days only) gets its first split's values there. Simulators of a period use
    # that period's constants (meta.by_split, brace.calib.fit.split_constants) either way.
    msp = "train" if "train" in by_split else next(iter(by_split))
    tr = by_split[msp]
    meta = AssetMeta(ticker=ticker, date="+".join(d["date"] for d in days if d["split"] == msp), tick=tick,
                     w=tr["w"], price=tr["price"], tick_bps=tr["tick_bps"], median_spread_ticks=tr["median_spread_ticks"],
                     large_tick=tr["large_tick"], aes=tr["aes"], daily_volume=tr["daily_volume_units"] * tr["aes"],
                     sigma_d=tr["sigma_d"], events_per_sec=tr["events_per_sec"])
    stats.update({"n_events_qr": int((ev.tix >= 0).sum()), "n_events_total": int(len(ev)),
                  "share_hidden": float((ev.kind == "H").mean()), "share_gap": float(ev.gap.mean()),
                  "share_out_window": float((~ev.in_window).mean()),
                  "normalisation": "v2: coarse tick w and sizes (aes_d) per day; split constants = day averages", "by_split": by_split, "by_day": by_day,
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
