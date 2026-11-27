"""BRACE v2 crypto venues (docs/DESIGN.md 3): Tardis.dev first-day-of-month files -> queue-reactive events.

Generalises brace.data.tardis (one Coinbase day) to any Tardis venue and several days per asset, with the v2
per-day normalisation (coarse tick and average event size of each day). The book update loop is the original one:
book rebuilt from the midnight snapshot, a size decrease is an execution if a trade at that price and on the matching
side occurs within +-5 ms, else a cancel; an increase is a limit order. v2 fixes: book cleared at every new snapshot; events recorded per message; venue-specific trade look-back.
Kept window per day: 13:30-20:00 UTC (the US
equity session, 6.5 h). The tick is inferred from the price grid of the first updates.
Evaluation only: no policy is trained or selected on crypto data.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from brace.data.lobster import AssetMeta, SIZE_EDGES, compute_pref, type_index
from brace.data.tardis import _walk
from brace.utils.common import get_logger

log = get_logger("data.tardis_v2")
RAW = "/wd/users/s24124/BRACE/data/raw"
VENUES = {"CB": ("coinbase", {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}),
          "BF": ("binance-futures", {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}),
          "BN": ("binance", {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}),
          "DB": ("deribit", {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL", "SOL": "SOL_USDC-PERPETUAL"})}
DAYS = [("2026-04-01", "train"), ("2026-05-01", "train")] + [(f"2026-{m:02d}-01", "test") for m in range(6, 12)]
WINDOW_UTC_H = (13.5, 20.0)
DAY_LEN = 23400.0


def files(venue, sym, date):
    if venue == "coinbase":
        b = f"{RAW}/tardis/coinbase_{{}}_{date}_{sym}.csv.gz"
    else:
        b = f"{RAW}/tardis_more/{venue}/{venue}_{{}}_{date}_{sym}.csv.gz"
    return b.format("incremental_book_L2"), b.format("trades")


def infer_tick(path):
    p = pd.read_csv(path, usecols=["price"], nrows=300000)["price"].values
    u = np.unique(np.round(p, 10))
    d = np.diff(u)
    d = d[d > 1e-12]
    return float(np.round(d.min(), 10))


# look-back for matching a size decrease to a trade: Binance (spot, futures) and Deribit publish book changes in
# 100-ms batches, so the trade that removed liquidity can precede the batch timestamp by up to ~100 ms; Coinbase's
# level-2 feed is per change (the original +-5 ms)
LOOKBACK_US = {"coinbase": 5000, "binance": 110000, "binance-futures": 110000, "deribit": 110000}


def crypto_day(book_path, trades_path, tick, date, K, lookback_us=5000):
    """One day's book events in the window, before size normalisation."""
    t_lo = pd.Timestamp(date).value // 1000 + int(WINDOW_UTC_H[0] * 3600e6)
    t_hi = pd.Timestamp(date).value // 1000 + int(WINDOW_UTC_H[1] * 3600e6)
    tr = pd.read_csv(trades_path, usecols=["timestamp", "side", "price", "amount"]).sort_values("timestamp")
    tt, tside = tr.timestamp.values, tr.side.values
    tpx, tamt = np.round(tr.price.values / tick).astype(np.int64), tr.amount.values
    bids, asks, rows, win = {}, {}, [], deque()
    ti = n_dec = n_amb = 0
    best_b = best_a = None
    prev_snap, n_resets = False, 0
    pending, bt = [], None
    st = {"ti": 0, "n_dec": 0, "n_amb": 0}

    def flush(t):
        """Record the level changes of one message (timestamp t) against the book after the whole message."""
        bb_, ba_ = best_b_ref[0](), best_a_ref[0]()
        while st["ti"] < len(tt) and tt[st["ti"]] <= t + 5000:
            win.append((tt[st["ti"]], tside[st["ti"]], tpx[st["ti"]], tamt[st["ti"]]))
            st["ti"] += 1
        while win and win[0][0] < t - lookback_us:
            win.popleft()
        if bids and asks and bb_ is not None and ba_ is not None and bb_ < ba_:
            qb = [bids.get(bb_ - i, 0.0) for i in range(K)]
            qa = [asks.get(ba_ + i, 0.0) for i in range(K)]
            spread = max(1, ba_ - bb_)
            for isb_, p_, d_ in pending:
                if abs(p_ - (bb_ if isb_ else ba_)) > 64 * spread:     # far from the touch: never in the K window
                    continue
                if d_ > 0:
                    kind, size = "L", d_
                else:
                    st["n_dec"] += 1
                    hit = "sell" if isb_ else "buy"
                    m = sum(x[3] for x in win if x[1] == hit and x[2] == p_)
                    kind = "M" if m > 0 else "C"
                    if m > 0 and m < -d_ * 0.99:
                        st["n_amb"] += 1
                    size = -d_
                rows.append((t / 1e6, kind, "bid" if isb_ else "ask", p_, size, bb_, ba_, qb, qa))
        pending.clear()
    best_b_ref, best_a_ref = [lambda: best_b], [lambda: best_a]
    for ch in pd.read_csv(book_path, usecols=["timestamp", "is_snapshot", "side", "price", "amount"], chunksize=2_000_000):
        ts_ = ch.timestamp.values
        if ts_[0] > t_hi:
            break
        sides, pxs, amts = ch.side.values, np.round(ch.price.values / tick).astype(np.int64), ch.amount.values
        snaps = ch.is_snapshot.values.astype(bool)
        for n in range(len(ch)):
            t = ts_[n]
            if t > t_hi:
                break
            # v2 fix: a new snapshot (after a reconnection at the exchange) REPLACES the book; the original Coinbase
            # loop ignored is_snapshot, which left stale levels (crossed or falsely wide books) on busy days
            if snaps[n] and not prev_snap:
                bids.clear(); asks.clear()
                best_b = best_a = None
                n_resets += 1
            prev_snap = snaps[n]
            isb = sides[n] == "bid"
            book = bids if isb else asks
            p, a = pxs[n], amts[n]
            old = book.get(p, 0.0)
            if a <= 0:
                book.pop(p, None)
                if isb and best_b is not None and p == best_b:
                    best_b = _walk(bids, p, -1)
                elif (not isb) and best_a is not None and p == best_a:
                    best_a = _walk(asks, p, +1)
            else:
                book[p] = a
                if isb:
                    best_b = p if best_b is None or p > best_b else best_b
                else:
                    best_a = p if best_a is None or p < best_a else best_a
            if t < t_lo:
                continue
            # v2 fix: Tardis splits one exchange message into one row per price level, all with the same timestamp.
            # Events are recorded only once the whole message is applied (book states in the middle of a message,
            # e.g. best level removed before its replacement is added, are artefacts with falsely wide spreads).
            if t != bt and pending:
                flush(bt)
            bt = t
            d = a - old
            if d != 0:
                pending.append((isb, p, d))
    if pending:
        flush(bt)
    trw = tr[(tr.timestamp >= t_lo) & (tr.timestamp <= t_hi)]
    return rows, {"t_lo": t_lo, "n_dec": st["n_dec"], "n_amb": st["n_amb"], "volume": float(trw.amount.sum()),
                  "book_resets": n_resets}


def day_frame(rows, info, tick, K, cfg):
    t = np.array([r[0] for r in rows]) - info["t_lo"] / 1e6
    kind = np.array([r[1] for r in rows]); side = np.array([r[2] for r in rows])
    px = np.array([r[3] for r in rows]); size = np.array([r[4] for r in rows], float)
    bb = np.array([r[5] for r in rows]); ba = np.array([r[6] for r in rows])
    qb = np.array([r[7] for r in rows]); qa = np.array([r[8] for r in rows])
    med = float(np.median(ba - bb))
    w = 1 if med <= cfg["data"]["large_tick_threshold"] else int(round(med))
    eta = 0.5 if w == 1 else max(0.5, cfg["data"]["hysteresis_frac"] * w)
    mid = (bb + ba) / 2.0
    pref_post = compute_pref(mid, w, eta)
    pref_pre = np.r_[pref_post[0], pref_post[:-1]]
    qpost = np.zeros((len(rows), 2 * K))
    ar = np.arange(len(rows))
    for i in range(K):
        bi = np.floor((pref_post - (bb - i)) / w).astype(int) + 1
        ai = np.floor(((ba + i) - pref_post) / w).astype(int) + 1
        okb, oka = (bi >= 1) & (bi <= K), (ai >= 1) & (ai <= K)
        np.add.at(qpost, (ar[okb], bi[okb] - 1), qb[okb, i])
        np.add.at(qpost, (ar[oka], K + ai[oka] - 1), qa[oka, i])
    qpre = np.vstack([qpost[:1], qpost[:-1]])
    lvl = np.where(side == "bid", np.floor((pref_pre - px) / w) + 1, np.floor((px - pref_pre) / w) + 1).astype(int)
    ev = pd.DataFrame({"t": t, "kind": kind, "side": side, "level": np.where(kind == "M", 1, lvl), "size": size,
                       "in_window": ((lvl >= 1) & (lvl <= K)) | (kind == "M"), "gap": lvl <= 0,
                       "dpref": pref_post - pref_pre, "pref_pre": pref_pre})
    for i in range(2 * K):
        ev[f"q{i}"] = qpre[:, i]
        ev[f"qp{i}"] = qpost[:, i]
    grid = np.arange(0, DAY_LEN, 300)
    idx = np.searchsorted(t, grid, side="right") - 1
    lr = np.diff(np.log(mid[idx[idx >= 0]] * tick))
    day = {"price": float(np.median(mid) * tick), "sigma_d": float(np.sqrt(np.sum(lr ** 2) * 23400 / DAY_LEN)),
           "volume": info["volume"], "median_spread_ticks": med, "w": w, "eta": eta, "large_tick": bool(w == 1),
           "ambiguous_share": info["n_amb"] / max(info["n_dec"], 1)}
    return ev, day


def process_crypto_asset(asset: str, cfg) -> dict:
    """asset = '<venue code>-<coin>', e.g. 'BF-BTC'. Days: DAYS (train days for constants only, test days)."""
    K = cfg["data"]["K"]
    code, coin = asset.split("-")
    venue, syms = VENUES[code]
    sym = syms[coin]
    evs, by_day, tick = [], {}, None
    for i, (date, split) in enumerate(DAYS):
        bp, tp = files(venue, sym, date)
        try:
            tick = tick or infer_tick(bp)
            rows, info = crypto_day(bp, tp, tick, date, K, lookback_us=LOOKBACK_US[venue])
        except FileNotFoundError:
            log.warning(f"{asset} {date}: file missing, day skipped")
            continue
        if len(rows) < 1000:
            log.warning(f"{asset} {date}: only {len(rows)} book events in the window, day skipped")
            continue
        ev, day = day_frame(rows, info, tick, K, cfg)
        day["book_resets"] = info["book_resets"]
        core = ev[ev.in_window & ev.kind.isin(["L", "C", "M"])]
        aes_d = float(core["size"].mean())
        ev["t"] = ev["t"] + 35100.0 + i * DAY_LEN
        ev["split"], ev["day"] = split, i
        ev["aes_d"], ev["w_d"] = np.float32(aes_d), np.int32(day["w"])
        evs.append(ev)
        by_day[date] = {"split": split, "index": i, "aes": aes_d, "price": day["price"], "volume": day["volume"],
                        "volume_units": day["volume"] / aes_d, "sigma_d": day["sigma_d"],
                        "tick_bps": 1e4 * tick * day["w"] / day["price"], "w": day["w"], "seconds": DAY_LEN,
                        "events_per_sec": len(core) / DAY_LEN, "median_spread_ticks": day["median_spread_ticks"],
                        "large_tick": day["large_tick"], "eta": day["eta"], "ambiguous_share": day["ambiguous_share"],
                        "book_resets": day["book_resets"]}
        log.info(f"{asset} {date} [{split}]: {len(ev)} events, tick {tick}, w {day['w']}, aes {aes_d:.4g}, "
                 f"book resets {day['book_resets']}")
    ev = pd.concat(evs, ignore_index=True)
    tix = np.full(len(ev), -1, dtype=np.int64)
    for kd in ("L", "C"):
        for sd in ("bid", "ask"):
            for lv in range(1, K + 1):
                m = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                tix[m.values] = type_index(kd, sd, lv, K)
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
    for spl in ("train", "test"):
        dd = [v for v in by_day.values() if v["split"] == spl]
        if not dd:
            continue
        by_split[spl] = {"price": float(np.mean([v["price"] for v in dd])), "tick_bps": float(np.mean([v["tick_bps"] for v in dd])),
                         "w": int(np.median([v["w"] for v in dd])), "large_tick": bool(np.mean([v["large_tick"] for v in dd]) >= 0.5),
                         "median_spread_ticks": float(np.median([v["median_spread_ticks"] for v in dd])),
                         "aes": float(np.mean([v["aes"] for v in dd])),
                         "daily_volume_units": float(np.mean([v["volume_units"] for v in dd])),
                         "sigma_d": float(np.sqrt(np.mean([v["sigma_d"] ** 2 for v in dd]))),
                         "events_per_sec": float(((ev.tix >= 0) & (ev.split == spl)).sum() / (len(dd) * DAY_LEN)),
                         "days": [k for k, v in by_day.items() if v["split"] == spl]}
    tr = by_split.get("train") or by_split["test"]
    meta = AssetMeta(ticker=asset, date="+".join(by_split.get("train", by_split["test"])["days"]), tick=tick, w=tr["w"],
                     price=tr["price"], tick_bps=tr["tick_bps"], median_spread_ticks=tr["median_spread_ticks"],
                     large_tick=tr["large_tick"], aes=tr["aes"], daily_volume=tr["daily_volume_units"] * tr["aes"],
                     sigma_d=tr["sigma_d"], events_per_sec=tr["events_per_sec"])
    stats = {"n_events_qr": int((ev.tix >= 0).sum()), "venue": venue, "symbol": sym, "by_split": by_split,
             "by_day": by_day, "window_utc_h": list(WINDOW_UTC_H), "source": "Tardis.dev free first-day-of-month files"}
    return {"events": ev, "meta": meta, "stats": stats}
