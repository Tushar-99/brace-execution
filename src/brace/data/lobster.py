"""LOBSTER parsing and conversion to queue-reactive (QR) event streams.

Pipeline (PDF 5B "Preprocessing"):
 1. keep regular hours, drop first/last 15 minutes;
 2. drop trading halts (type 7), crossed/locked books;
 3. map LOBSTER types: 1 -> limit (L), 2/3 -> cancel (C), 4 -> market (M, aggregated per
    timestamp/side), 5 hidden executions counted in volume only, 6 cross trades dropped;
 4. normalise sizes by AES computed on the training split only;
    (v2 note, 2026-11-28: in v2 this v1 reader is used only for the LOBSTER 2012 sample day, whose whole
    9:45-15:45 window is labelled 'train' (scripts/v2_market.py), so 'training split' = that day. The v2 ITCH,
    IEX and CHI-X data go through brace.data.itch.process_asset, which normalises per day: columns aes_d, w_d.)
 5. pad thin books with zeros (bins with no visible volume have size 0).

State representation (Huang, Lehalle & Rosenbaum 2015): a reference price p_ref lives on the
grid {(k+1/2) w}; queue i on the ask side is the visible volume in [p_ref+(i-1)w, p_ref+iw),
on the bid side the volume in (p_ref-iw, p_ref-(i-1)w]. For large-tick assets w = 1 tick and
p_ref follows Huang et al. (mid when spread is odd, previous p_ref on ties). For small-tick
assets the tick is coarse-grained to w = median spread (in ticks), with a hysteresis band
eta = max(0.5 tick, 0.15 w) to avoid p_ref flapping (documented assumption A-D2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from brace.utils.common import DATA_RAW, DATA_PROC, save_json, file_hash, get_logger

log = get_logger("data.lobster")

# global event-size bins (AES units) shared by the empirical pmfs and neural size heads
SIZE_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0,
                       13.0, 17.0, 25.0, 40.0, 100.0])
N_SIZE_BINS = len(SIZE_EDGES) - 1

# event-type indices used everywhere (K levels per side)
#   L_bid1..K, L_ask1..K, C_bid1..K, C_ask1..K, M_bid, M_ask
def n_types(K: int) -> int:
    return 4 * K + 2


def type_index(kind: str, side: str, level: int, K: int) -> int:
    s = 0 if side == "bid" else 1
    if kind == "L":
        return s * K + (level - 1)
    if kind == "C":
        return 2 * K + s * K + (level - 1)
    if kind == "M":
        return 4 * K + s
    raise ValueError(kind)


@dataclass
class AssetMeta:
    ticker: str
    date: str
    tick: float          # dollars
    w: int               # coarse tick in ticks
    price: float         # median mid (dollars)
    tick_bps: float      # 1 coarse tick in bps of price
    median_spread_ticks: float
    large_tick: bool
    aes: float           # average event size (shares), training split
    daily_volume: float  # shares (visible + hidden executions), full session
    sigma_d: float       # daily volatility estimate (fraction)
    events_per_sec: float


def _read_lobster(ticker: str, date: str, levels: int):
    base = DATA_RAW / "lobster"
    mf = base / f"{ticker}_{date}_34200000_57600000_message_{levels}.csv"
    of = base / f"{ticker}_{date}_34200000_57600000_orderbook_{levels}.csv"
    m = pd.read_csv(mf, header=None, usecols=range(6),
                    names=["time", "type", "oid", "size", "price", "dir"])
    ob = pd.read_csv(of, header=None).values.astype(np.float64)
    assert len(m) == len(ob), "message/orderbook length mismatch"
    return m, ob, {"message_sha": file_hash(mf), "orderbook_sha": file_hash(of)}


def compute_pref(mid_t: np.ndarray, w: int, eta: float) -> np.ndarray:
    """Reference price in ticks on grid (k+1/2) w with hysteresis.

    mid_t: mid price in ticks (multiples of 0.5). Returns p_ref in ticks.
    p_ref changes when |mid - p_ref| >= 0.5 w + eta; new p_ref = nearest grid point.
    For w = 1 and eta = 0.5 this reproduces Huang et al. (ties keep previous p_ref).
    """
    out = np.empty_like(mid_t)
    p = (np.floor(mid_t[0] / w) + 0.5) * w
    thr = 0.5 * w + eta - 1e-9
    for n in range(len(mid_t)):
        d = mid_t[n] - p
        if d >= thr or -d >= thr:
            p = (np.floor(mid_t[n] / w) + 0.5) * w
        out[n] = p
    return out


def bin_book(ob: np.ndarray, pref_t: np.ndarray, tick: float, w: int, K: int, levels: int):
    """Aggregate a LOBSTER book snapshot (ticks) into K bins per side relative to p_ref.

    Returns q [n, 2K] with q[:, :K] bid bins 1..K, q[:, K:] ask bins 1..K (shares)."""
    n = len(ob)
    q = np.zeros((n, 2 * K))
    for j in range(levels):
        ap = ob[:, 4 * j] / 1e4 / tick
        asz = ob[:, 4 * j + 1]
        bp = ob[:, 4 * j + 2] / 1e4 / tick
        bsz = ob[:, 4 * j + 3]
        valid_a = (ob[:, 4 * j] < 9e9) & (asz > 0)
        valid_b = (ob[:, 4 * j + 2] > -9e9) & (bsz > 0)
        ia = np.floor((ap - pref_t) / w).astype(np.int64) + 1          # ask bin
        ib = np.floor((pref_t - bp) / w).astype(np.int64) + 1          # bid bin
        for i in range(1, K + 1):
            q[:, K + i - 1] += np.where(valid_a & (ia == i), asz, 0.0)
            q[:, i - 1] += np.where(valid_b & (ib == i), bsz, 0.0)
    return q


def process_asset(ticker: str, cfg: dict) -> dict:
    dcfg = cfg["data"]
    K, levels, tick = dcfg["K"], dcfg["levels"], dcfg["tick"]
    date = dcfg["lobster_date"]
    m, ob, hashes = _read_lobster(ticker, date, levels)
    n0 = len(m)
    sess = dcfg["session"]
    t_lo = sess["start"] + 60 * sess["drop_open_min"]
    t_hi = sess["end"] - 60 * sess["drop_close_min"]

    # --- filters
    halt = m["type"].values == 7
    if halt.any():
        log.warning(f"{ticker}: {halt.sum()} halt messages; dropping halted spans")
    ap1, bp1 = ob[:, 0] / 1e4, ob[:, 2] / 1e4
    valid_book = (ob[:, 0] < 9e9) & (ob[:, 2] > -9e9) & (ap1 > bp1)   # drop crossed/locked
    keep = (m["time"].values >= t_lo) & (m["time"].values < t_hi) & valid_book & ~halt
    keep &= m["type"].values != 6                                      # cross trades
    stats = {"n_messages": n0, "n_in_window": int(((m.time >= t_lo) & (m.time < t_hi)).sum()),
             "n_crossed_or_locked": int((~valid_book).sum()), "n_halt": int(halt.sum()),
             "n_cross_trades": int((m["type"].values == 6).sum())}

    # previous-state book: the orderbook row n is the state AFTER message n.
    ob_prev = np.vstack([ob[:1], ob[:-1]])
    mid_prev = (ob_prev[:, 0] + ob_prev[:, 2]) / 2 / 1e4 / tick       # ticks
    mid_post = (ob[:, 0] + ob[:, 2]) / 2 / 1e4 / tick
    spread_ticks = (ob[:, 0] - ob[:, 2]) / 1e4 / tick

    med_spread = float(np.median(spread_ticks[keep]))
    large = med_spread <= dcfg["large_tick_threshold"]
    w = 1 if large else int(round(med_spread))
    eta = 0.5 if large else max(0.5, dcfg["hysteresis_frac"] * w)

    sel = np.where(keep)[0]
    # p_ref sequence computed on post-event mids of kept rows (pre-event p_ref = shifted)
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

    # --- classify each message relative to pre-event p_ref
    # side of the resting order: dir=+1 buy limit (bid), dir=-1 sell limit (ask)
    is_bid = dirn == 1
    lvl = np.where(is_bid, np.floor((pref_pre - price_t) / w) + 1,
                   np.floor((price_t - pref_pre) / w) + 1).astype(np.int64)
    kind = np.full(len(mm), "", dtype=object)
    kind[typ == 1] = "L"
    kind[(typ == 2) | (typ == 3)] = "C"
    kind[typ == 4] = "M"
    kind[typ == 5] = "H"   # hidden execution: volume only
    in_window = (lvl >= 1) & (lvl <= K)
    # orders placed on the "wrong" side of p_ref (e.g. buy limit inside the ask bin after a
    # depletion) are part of the price-move mechanism (theta) and are not counted as L events
    gap = (lvl <= 0)
    dpref = pref_post - pref_pre

    ev = pd.DataFrame({"t": t, "kind": kind, "side": np.where(is_bid, "bid", "ask"),
                       "level": lvl, "size": size, "in_window": in_window, "gap": gap,
                       "dpref": dpref, "pref_pre": pref_pre})
    for i in range(2 * K):
        ev[f"q{i}"] = q_pre[:, i]
        ev[f"qp{i}"] = q_post[:, i]

    # aggregate market-order executions: consecutive type-4 at same time & side -> one event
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
    # market orders always hit the best non-empty queue: assign level 1 (QR convention)
    ev.loc[ev.kind == "M", "level"] = 1
    ev.loc[ev.kind == "M", "in_window"] = True

    # --- splits (intraday temporal; PDF splits by year are impossible with one sample day)
    sp = dcfg["splits"]
    ev["split"] = np.select([(ev.t >= sp["train"][0]) & (ev.t < sp["train"][1]),
                             (ev.t >= sp["val"][0]) & (ev.t < sp["val"][1]),
                             (ev.t >= sp["test"][0]) & (ev.t < sp["test"][1])],
                            ["train", "val", "test"], default="none")

    # --- AES on the training split only (QR events inside the window)
    tr = ev[(ev.split == "train") & ev.in_window & ev.kind.isin(["L", "C", "M"])]
    aes = float(tr["size"].mean())

    # QR type index; -1 for events outside the model (deep levels, hidden, gap)
    tix = np.full(len(ev), -1, dtype=np.int64)
    for kd in ("L", "C"):
        for sd in ("bid", "ask"):
            for lv in range(1, K + 1):
                mask = (ev.kind == kd) & (ev.side == sd) & (ev.level == lv) & ~ev.gap
                tix[mask.values] = type_index(kd, sd, lv, K)
    # M: execution of bid limit order = sell market order hitting the bid
    tix[((ev.kind == "M") & (ev.side == "bid")).values] = type_index("M", "bid", 1, K)
    tix[((ev.kind == "M") & (ev.side == "ask")).values] = type_index("M", "ask", 1, K)
    ev["tix"] = tix
    # fractional sizes in AES units (no rounding bias), capped; plus global size-bin index
    ev["su"] = np.clip(ev["size"].values / aes, 1e-3, SIZE_EDGES[-1]).astype(np.float32)
    ev["sbin"] = np.clip(np.searchsorted(SIZE_EDGES, ev["su"].values, side="right") - 1, 0, len(SIZE_EDGES) - 2)
    ev["usize"] = ev["su"]
    for i in range(2 * K):
        # AES units; a non-empty queue is at least one unit (rounding must not empty a queue)
        for src, dst in ((f"q{i}", f"n{i}"), (f"qp{i}", f"np{i}")):
            x = ev[src].values
            ev[dst] = np.where(x > 0, np.maximum(1, np.round(x / aes)), 0).astype(np.int64)

    # --- asset meta
    vol_all = m.loc[m["type"].isin([4, 5]), "size"].sum()
    mid_d = (ob[:, 0] + ob[:, 2]) / 2 / 1e4
    keep_mid = mid_d[keep]
    tt = m["time"].values[keep]
    # daily vol: 5-min realised variance over the session (excl. first/last 15 min) scaled to 6.5h
    grid = np.arange(t_lo, t_hi + 1, 300)
    idx = np.searchsorted(tt, grid, side="right") - 1
    idx = idx[idx >= 0]
    lr = np.diff(np.log(keep_mid[idx]))
    sigma_d = float(np.sqrt(np.sum(lr ** 2) * (23400 / (t_hi - t_lo))))
    price = float(np.median(keep_mid))
    meta = AssetMeta(ticker=ticker, date=date, tick=tick, w=w, price=price,
                     tick_bps=1e4 * tick * w / price, median_spread_ticks=med_spread,
                     large_tick=bool(large), aes=aes, daily_volume=float(vol_all),
                     sigma_d=sigma_d, events_per_sec=float((ev.tix >= 0).sum() / (t_hi - t_lo)))
    stats.update({"n_events_qr": int((ev.tix >= 0).sum()), "n_events_total": int(len(ev)),
                  "share_hidden": float((ev.kind == "H").mean()),
                  "share_gap": float(ev.gap.mean()), "share_out_window": float((~ev.in_window).mean()),
                  "eta_ticks": eta, **hashes})
    return {"events": ev, "meta": meta, "stats": stats}


def build_all(cfg: dict) -> dict:
    out = {}
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    for tk in cfg["data"]["assets"]:
        p = DATA_PROC / f"events_{tk}.parquet"
        mp = DATA_PROC / f"meta_{tk}.json"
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


def load_meta(ticker: str):
    from brace.utils.common import load_json
    j = load_json(DATA_PROC / f"meta_{ticker}.json")
    meta = AssetMeta(**j["meta"])
    meta.by_split = j["stats"].get("by_split")          # v2: constants per period (brace.data.itch.process_asset)
    meta.by_day = j["stats"].get("by_day")              # v2: constants per day
    return meta, j["stats"]


def load_events(ticker: str, split: str | None = None, day: int | None = None, t_range: tuple | None = None,
                columns: list | None = None) -> tuple[pd.DataFrame, AssetMeta, dict]:
    """Events of one asset. v2: rows can be restricted at read time (split, day index, time range) and the text
    columns kind / side are read as categories: ten event days of a busy stock are ~70 million rows, and reading the
    whole file as objects needed more memory than a DGX job has (48 GB)."""
    import pyarrow.parquet as pq
    filters = []
    if split is not None:
        filters.append(("split", "==", split))
    if day is not None:
        filters.append(("day", "==", int(day)))
    if t_range is not None:
        filters += [("t", ">=", float(t_range[0])), ("t", "<", float(t_range[1]))]
    rd = [c for c in ("kind", "side") if columns is None or c in columns]
    ev = pq.read_table(DATA_PROC / f"events_{ticker}.parquet", columns=columns, filters=filters or None,
                       read_dictionary=rd).to_pandas()
    meta, stats = load_meta(ticker)
    return ev, meta, stats
