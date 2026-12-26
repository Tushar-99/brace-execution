"""Rebuild LOBSTER-format messages and order-book snapshots from tools/itch_filter records.

  zcat DAY.gz | tools/itch_filter AAPL MSFT ... > day.bin 2> day.log
  python tools/itch_to_lobster.py day.bin 2025-12-12 data/itch/lobster AAPL MSFT ...   (symbols in the same order)
  python tools/itch_to_lobster.py --epoch day.bin 2026-11-10 data/iex/lobster AAPL ...  (records from tools/iex_filter:
      time stamps are ns since the POSIX epoch and are converted to New York time of day)

One file per symbol: <SYM>_<date>_lob<L>.npz with
  time (s after midnight), type, oid, size, price (1e-4 $), dir   -- LOBSTER message columns
  ob [n, 4 L]: ask price 1, ask size 1, bid price 1, bid size 1, ... (state after the event; empty levels use
               LOBSTER's dummies 9999999999 / -9999999999 with size 0)
  checks: counts used to validate the reconstruction
LOBSTER event types: 1 new limit order, 2 partial cancellation, 3 deletion, 4 execution of a visible order,
5 execution of a hidden order, 6 cross trade, 7 trading halt. A replace (ITCH U) becomes a deletion followed by
a new order at the same time stamp, as in LOBSTER. Only 09:30-16:00 is written; the book is built from the
start of the day.
IEX records: M (order modify to a new total size and price) becomes a partial cancellation when only the size falls
and the order keeps its priority, otherwise a deletion followed by a new order with the same id; K clears the book.
"""
import argparse
import tempfile
import os
from bisect import bisect_left, insort
from pathlib import Path

import numpy as np

REC = np.dtype([("type", "u1"), ("side", "u1"), ("sym", "<u2"), ("shares", "<u4"), ("ts", "<u8"), ("ref", "<u8"),
                ("ref2", "<u8"), ("price", "<u4"), ("flag", "u1"), ("pad", "u1", 3)])
T0, T1 = 34200 * 10 ** 9, 57600 * 10 ** 9
ASK_DUMMY, BID_DUMMY = 9999999999, -9999999999
HALT = {ord("H"): -1, ord("P"): -1, ord("Q"): 0, ord("T"): 1}


def rebuild(r: np.ndarray, L: int = 10):
    orders = {}                                   # ref -> [dir, price, shares]
    size = ({}, {})                               # price -> visible size; index 0 bid, 1 ask
    px = ([], [])                                 # sorted price lists (ascending)
    n_max = 2 * len(r)
    M = np.zeros((n_max, 6), dtype=np.int64)      # ts, type, oid, size, price, dir
    OB = np.zeros((n_max, 4 * L), dtype=np.int64)
    n = 0
    chk = {"unknown_ref": 0, "crossed_rows": 0, "exec_off_best": 0, "exec_visible": 0, "negative_size": 0}

    def add(side, price, sh):
        d = size[side]
        if price in d:
            d[price] += sh
        else:
            d[price] = sh
            insort(px[side], price)

    def sub(side, price, sh):
        d = size[side]
        left = d.get(price, 0) - sh
        if left > 0:
            d[price] = left
        else:
            if left < 0:
                chk["negative_size"] += 1
            if price in d:
                del d[price]
                lst = px[side]
                del lst[bisect_left(lst, price)]

    def emit(ts, typ, oid, sh, price, direction):
        nonlocal n
        if not (T0 <= ts <= T1):
            return
        M[n] = (ts, typ, oid, sh, price, direction)
        row = OB[n]
        asks, bids, sa, sb = px[1], px[0], size[1], size[0]
        na, nb = len(asks), len(bids)
        for i in range(L):
            j = 4 * i
            if i < na:
                p = asks[i]
                row[j], row[j + 1] = p, sa[p]
            else:
                row[j] = ASK_DUMMY
            if i < nb:
                p = bids[nb - 1 - i]
                row[j + 2], row[j + 3] = p, sb[p]
            else:
                row[j + 2] = BID_DUMMY
        if na and nb and bids[-1] >= asks[0]:
            chk["crossed_rows"] += 1
        n += 1

    A, F, E, C, X, D, U, P, Q, H, MOD, CLR = (ord(c) for c in "AFECXDUPQHMK")
    for t, sd, sh, ts, ref, ref2, price, flag in zip(r["type"].tolist(), r["side"].tolist(), r["shares"].tolist(),
                                                      r["ts"].tolist(), r["ref"].tolist(), r["ref2"].tolist(),
                                                      r["price"].tolist(), r["flag"].tolist()):
        if t == A or t == F:
            s = 0 if sd == 66 else 1
            orders[ref] = [s, price, sh]
            add(s, price, sh)
            emit(ts, 1, ref, sh, price, 1 if s == 0 else -1)
        elif t == E or t == C:
            o = orders.get(ref)
            if o is None:
                chk["unknown_ref"] += 1
                continue
            s, p = o[0], o[1]
            if T0 <= ts <= T1:
                chk["exec_visible"] += 1
                best = px[0][-1] if s == 0 else px[1][0]
                if p != best:
                    chk["exec_off_best"] += 1
            sub(s, p, sh)
            o[2] -= sh
            if o[2] <= 0:
                del orders[ref]
            emit(ts, 4, ref, sh, p, 1 if s == 0 else -1)
        elif t == X:
            o = orders.get(ref)
            if o is None:
                chk["unknown_ref"] += 1
                continue
            sub(o[0], o[1], sh)
            o[2] -= sh
            emit(ts, 2, ref, sh, o[1], 1 if o[0] == 0 else -1)
        elif t == D:
            o = orders.pop(ref, None)
            if o is None:
                chk["unknown_ref"] += 1
                continue
            sub(o[0], o[1], o[2])
            emit(ts, 3, ref, o[2], o[1], 1 if o[0] == 0 else -1)
        elif t == U:
            o = orders.pop(ref, None)
            if o is None:
                chk["unknown_ref"] += 1
                continue
            sub(o[0], o[1], o[2])
            emit(ts, 3, ref, o[2], o[1], 1 if o[0] == 0 else -1)
            orders[ref2] = [o[0], price, sh]
            add(o[0], price, sh)
            emit(ts, 1, ref2, sh, price, 1 if o[0] == 0 else -1)
        elif t == MOD:
            o = orders.get(ref)
            if o is None:
                chk["unknown_ref"] += 1
                continue
            s, d = o[0], (1 if o[0] == 0 else -1)
            if price == o[1] and sh < o[2] and (flag & 1):
                sub(s, o[1], o[2] - sh)
                cut = o[2] - sh
                o[2] = sh
                emit(ts, 2, ref, cut, o[1], d)
            elif price == o[1] and sh == o[2]:
                pass                                   # priority change only: the visible book is unchanged
            else:
                sub(s, o[1], o[2])
                emit(ts, 3, ref, o[2], o[1], d)
                o[1], o[2] = price, sh
                add(s, price, sh)
                emit(ts, 1, ref, sh, price, d)
        elif t == CLR:
            orders.clear()
            for k in (0, 1):
                size[k].clear()
                px[k].clear()
        elif t == P:
            emit(ts, 5, ref, sh, price, 1 if sd == 66 else (-1 if sd == 83 else 0))
        elif t == Q:
            emit(ts, 6, 0, sh, price, 0)
        elif t == H:
            emit(ts, 7, 0, 0, HALT.get(flag, 0), 0)
    return M[:n], OB[:n], chk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", action="store_true")
    parser.add_argument("--only", help="comma-separated subset, retaining the input symbol indices")
    parser.add_argument("src", type=Path)
    parser.add_argument("date")
    parser.add_argument("out", type=Path)
    parser.add_argument("symbols", nargs="+")
    args = parser.parse_args()
    src, date, out, syms = args.src, args.date, args.out, args.symbols
    selected = set(args.only.split(",")) if args.only else set(syms)
    if not selected <= set(syms) or len(syms) != len(set(syms)):
        parser.error("Unknown or duplicated symbol in reconstruction")
    L = 10
    out.mkdir(parents=True, exist_ok=True)
    nbytes = src.stat().st_size
    if nbytes % REC.itemsize:
        raise ValueError("Incomplete fixed-width message record")
    r = np.memmap(src, dtype=REC, mode="r") if nbytes else np.empty(0, dtype=REC)
    midnight = None
    if args.epoch:                                          # ns since epoch (UTC) -> ns after New York midnight
        from datetime import datetime
        from zoneinfo import ZoneInfo
        y, mth, d = (int(x) for x in date.split("-"))
        midnight = int(datetime(y, mth, d, tzinfo=ZoneInfo("America/New_York")).timestamp()) * 10 ** 9
    for i, s in enumerate(syms):
        if s not in selected:
            continue
        x = r[r["sym"] == i]
        if midnight is not None:
            x = x[(x["ts"] >= midnight) & (x["ts"] < midnight + 86400 * 10 ** 9)]
            x["ts"] -= np.uint64(midnight)
        if len(x) == 0:
            print(f"{s} {date}: no messages")
            continue
        M, OB, chk = rebuild(x, L)
        vis = M[M[:, 1] == 4]
        final = out / f"{s}_{date}_lob{L}.npz"
        with tempfile.TemporaryDirectory(dir=out) as staging:
            staged = Path(staging) / final.name
            np.savez_compressed(staged, time=M[:, 0] / 1e9, type=M[:, 1].astype(np.int8), oid=M[:, 2],
                                size=M[:, 3].astype(np.int64), price=M[:, 4], dir=M[:, 5].astype(np.int8), ob=OB,
                                checks=np.array([f"{k}={v}" for k, v in chk.items()]))
            os.replace(staged, final)
        mid = (OB[:, 0] + OB[:, 2]) / 2e4
        ok = (OB[:, 0] != ASK_DUMMY) & (OB[:, 2] != BID_DUMMY)
        print(f"{s} {date}: rows {len(M)}  visible exec vol {int(vis[:, 3].sum())}  mid {np.median(mid[ok]) if ok.any() else float('nan'):.2f}  "
              f"median spread {np.median((OB[ok, 0] - OB[ok, 2]) / 100) if ok.any() else float('nan'):.1f}c  " +
              "  ".join(f"{k}={v}" for k, v in chk.items()), flush=True)


if __name__ == "__main__":
    main()
