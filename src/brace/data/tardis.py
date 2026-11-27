"""Tardis.dev crypto L2 (Coinbase SOL-USD) -> QR event stream in the LOBSTER-derived format.

Incremental L2 updates give the absolute size at a price level. Book reconstruction starts at
midnight (warm-up) and events are kept inside the US session window. A size decrease is an
execution (M) if a trade at that price on the matching side occurs within +-5 ms, else a cancel
(C); an increase is a limit order (L). The share of ambiguous decreases (partially matched) is
reported (PDF 5B step 6). The whole window is used to calibrate an EVALUATION-ONLY simulator
(out-of-market shift test, E9); no policy is ever trained on it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict

import numpy as np
import pandas as pd

from brace.data.lobster import AssetMeta, SIZE_EDGES, type_index
from brace.utils.common import DATA_PROC, DATA_RAW, get_logger, save_json

log = get_logger("data.tardis")


def _walk(book: dict, p: int, step: int, max_steps: int = 2000):
    q = p
    for _ in range(max_steps):
        q += step
        if q in book:
            return q
    if not book:
        return None
    return max(book) if step < 0 else min(book)


def process_crypto(cfg) -> dict:
    cc = cfg["data"]["crypto"]
    K, tick = cfg["data"]["K"], cc["tick"]
    base = DATA_RAW / "tardis"
    sym = cc["symbol"]
    t_lo = pd.Timestamp(cc["date"]).value // 1000 + int(cc["start_utc_h"] * 3600e6)
    t_hi = pd.Timestamp(cc["date"]).value // 1000 + int(cc["end_utc_h"] * 3600e6)
    tr = pd.read_csv(base / f"coinbase_trades_{cc['date']}_{sym}.csv.gz", usecols=["timestamp", "side", "price", "amount"])
    tr = tr.sort_values("timestamp").reset_index(drop=True)
    tt, tside, tpx, tamt = tr.timestamp.values, tr.side.values, np.round(tr.price.values / tick).astype(np.int64), tr.amount.values
    bids, asks = {}, {}
    rows = []
    win = deque()
    ti = 0
    n_dec = n_amb = 0
    best_b = best_a = None
    reader = pd.read_csv(base / f"coinbase_incremental_book_L2_{cc['date']}_{sym}.csv.gz",
                         usecols=["timestamp", "is_snapshot", "side", "price", "amount"], chunksize=2_000_000)
    for ch in reader:
        ts_ = ch.timestamp.values
        if ts_[0] > t_hi:
            break
        sides = ch.side.values
        pxs = np.round(ch.price.values / tick).astype(np.int64)
        amts = ch.amount.values
        for n in range(len(ch)):
            t = ts_[n]
            if t > t_hi:
                break
            isb = sides[n] == "bid"
            book = bids if isb else asks
            p, a = pxs[n], amts[n]
            old = book.get(p, 0.0)
            if a <= 0:
                book.pop(p, None)
                # incremental best-price maintenance: walk away from a deleted best level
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
            # trades up to t + 5ms enter the matching window
            while ti < len(tt) and tt[ti] <= t + 5000:
                win.append((tt[ti], tside[ti], tpx[ti], tamt[ti]))
                ti += 1
            while win and win[0][0] < t - 5000:
                win.popleft()
            if not bids or not asks or best_b is None or best_a is None:
                continue
            bb, ba = best_b, best_a
            if bb >= ba:
                continue
            d = a - old
            if d == 0:
                continue
            side = "bid" if book is bids else "ask"
            if d > 0:
                kind, size = "L", d
            else:
                n_dec += 1
                hit = "sell" if side == "bid" else "buy"
                m = sum(x[3] for x in win if x[1] == hit and x[2] == p)
                if m > 0:
                    kind = "M"
                    if m < -d * 0.99:
                        n_amb += 1
                else:
                    kind = "C"
                size = -d
            rows.append((t / 1e6, kind, side, p, size, bb, ba,
                         [bids.get(bb - i, 0.0) for i in range(K)], [asks.get(ba + i, 0.0) for i in range(K)]))
    log.info(f"crypto: {len(rows)} book events, ambiguous decreases {n_amb}/{n_dec}")
    t = np.array([r[0] for r in rows])
    t = t - t[0]
    kind = np.array([r[1] for r in rows])
    side = np.array([r[2] for r in rows])
    px = np.array([r[3] for r in rows])
    size = np.array([r[4] for r in rows])
    bb = np.array([r[5] for r in rows])
    ba = np.array([r[6] for r in rows])
    qb = np.array([r[7] for r in rows])
    qa = np.array([r[8] for r in rows])
    spread = ba - bb
    med = float(np.median(spread))
    w = 1 if med <= cfg["data"]["large_tick_threshold"] else int(round(med))
    # post-event state (rows store the book AFTER the update); bins on the w-grid around p_ref
    from brace.data.lobster import compute_pref
    mid = (bb + ba) / 2.0
    pref_post = compute_pref(mid, w, 0.5 if w == 1 else max(0.5, cfg["data"]["hysteresis_frac"] * w))
    pref_pre = np.r_[pref_post[0], pref_post[:-1]]
    qpost = np.zeros((len(rows), 2 * K))
    ar = np.arange(len(rows))
    for i in range(K):                            # price levels best-i (bid) / best+i (ask), w = 1 grid
        bi = np.floor((pref_post - (bb - i)) / w).astype(int) + 1
        ai = np.floor(((ba + i) - pref_post) / w).astype(int) + 1
        okb, oka = (bi >= 1) & (bi <= K), (ai >= 1) & (ai <= K)
        np.add.at(qpost, (ar[okb], bi[okb] - 1), qb[okb, i])
        np.add.at(qpost, (ar[oka], K + ai[oka] - 1), qa[oka, i])
    qpre = np.vstack([qpost[:1], qpost[:-1]])
    lvl = np.where(side == "bid", np.floor((pref_pre - px) / w) + 1, np.floor((px - pref_pre) / w) + 1).astype(int)
    ev = pd.DataFrame({"t": t, "kind": kind, "side": side, "level": np.where(kind == "M", 1, lvl), "size": size,
                       "in_window": (lvl >= 1) & (lvl <= K) | (kind == "M"), "gap": lvl <= 0, "dpref": pref_post - pref_pre,
                       "pref_pre": pref_pre, "split": "train"})
    for i in range(2 * K):
        ev[f"q{i}"] = qpre[:, i]
        ev[f"qp{i}"] = qpost[:, i]
    tix = np.full(len(ev), -1)
    for kd in ("L", "C"):
        for sd in ("bid", "ask"):
            for lv in range(1, K + 1):
                m = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                tix[m.values] = type_index(kd, sd, lv, K)
    tix[((ev.kind == "M") & (ev.side == "bid")).values] = 4 * K
    tix[((ev.kind == "M") & (ev.side == "ask")).values] = 4 * K + 1
    ev["tix"] = tix
    aes = float(ev.loc[ev.tix >= 0, "size"].mean())
    ev["su"] = np.clip(ev["size"].values / aes, 1e-3, SIZE_EDGES[-1]).astype(np.float32)
    ev["sbin"] = np.clip(np.searchsorted(SIZE_EDGES, ev["su"].values, side="right") - 1, 0, len(SIZE_EDGES) - 2)
    ev["usize"] = ev["su"]
    for i in range(2 * K):
        for src, dst in ((f"q{i}", f"n{i}"), (f"qp{i}", f"np{i}")):
            x = ev[src].values
            ev[dst] = np.where(x > 0, np.maximum(1, np.round(x / aes)), 0).astype(np.int64)
    price = float(np.median(mid) * tick)
    T = t[-1]
    trw = tr[(tr.timestamp >= t_lo) & (tr.timestamp <= t_hi)]
    vol_day = float(trw.amount.sum()) * 86400.0 / T * (23400 / 86400)    # scaled to a 6.5h "day"
    grid = np.arange(0, T, 300)
    idx = np.searchsorted(t, grid, side="right") - 1
    lr = np.diff(np.log(mid[idx[idx >= 0]] * tick))
    sigma_d = float(np.sqrt(np.sum(lr ** 2) * 23400 / T))
    tk = sym.replace("-", "")
    meta = AssetMeta(ticker=tk, date=cc["date"], tick=tick, w=w, price=price, tick_bps=1e4 * tick * w / price,
                     median_spread_ticks=med, large_tick=bool(w == 1), aes=aes, daily_volume=vol_day, sigma_d=sigma_d,
                     events_per_sec=float((ev.tix >= 0).sum() / T))
    stats = {"n_events_qr": int((ev.tix >= 0).sum()), "ambiguous_share": n_amb / max(n_dec, 1),
             "window_utc_h": [cc["start_utc_h"], cc["end_utc_h"]], "volume_scaling": "session volume rescaled to 6.5h"}
    ev.to_parquet(DATA_PROC / f"events_{tk}.parquet", index=False)
    save_json({"meta": asdict(meta), "stats": stats}, DATA_PROC / f"meta_{tk}.json")
    log.info(f"crypto meta {asdict(meta)} stats {stats}")
    return {"meta": asdict(meta), "stats": stats}


def build_crypto_params(cfg, dev="cuda"):
    import torch
    from brace.calib.fit import build_tables, fit_theta
    tk = cfg["data"]["crypto"]["symbol"].replace("-", "")
    tab, ex = build_tables(cfg, "train", assets=[tk])
    res = fit_theta(tab, ex, cfg, dev=dev, rounds=1)
    torch.save({"tables": tab}, DATA_PROC / "sim_params_crypto.pt")
    save_json(res, DATA_PROC.parent.parent / "results" / "calibration" / "crypto_theta.json")
    return res
