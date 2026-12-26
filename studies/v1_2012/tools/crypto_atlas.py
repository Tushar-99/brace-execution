"""Data atlas, crypto: one row of order-book statistics per (source, pair, UTC day), all measured the same way.

  python -I tools/crypto_atlas.py OUT.jsonl [--workers 6] [--days first|first+mid] [--part i/n]   (then tools/atlas_merge.py)

Sources (data/raw): bybit (USDT perpetual, 500/200 levels, snapshot + deltas), bybit_spot (200 levels), okx (spot,
400 levels), coinbase (Tardis incremental_book_L2, full depth), binance (USD-M futures "bookDepth": depth within
+-1..5 % of mid, ~1-minute snapshots; only the depth columns are filled). Days: the first day of each month (the only
days Tardis Coinbase has), optionally also the 15th.
Order books are rebuilt from snapshot + updates and sampled once per second (Coinbase: every 10 s, its book is full depth):
  updates, updates_per_s, max_gap_s / gaps_over_5s / snapshots (feed outages, re-snapshots), spread_bps_mean / _med, crossed_frac, top1_usd (best bid + best ask size x price),
  depth_10bps_usd / depth_50bps_usd / depth_1pct_usd / depth_5pct_usd (both sides, notional within that distance
  of mid), mid_open, mid_close, ret_bps, rv_1min_bps (sqrt of summed squared 1-minute mid log returns),
  trades, volume_usd, mean_trade_usd (bybit, bybit_spot, coinbase trades files).
"""
import csv
import gzip
import io
import json
import sys
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

RAW = Path("/wd/users/s24124/BRACE/data/raw")
PAIRS = {"BTC": {"bybit": "BTCUSDT", "bybit_spot": "BTCUSDT", "okx": "BTC-USDT", "coinbase": "BTC-USD", "binance": "BTCUSDT"},
         "ETH": {"bybit": "ETHUSDT", "bybit_spot": "ETHUSDT", "okx": "ETH-USDT", "coinbase": "ETH-USD", "binance": "ETHUSDT"},
         "SOL": {"bybit": "SOLUSDT", "bybit_spot": "SOLUSDT", "okx": "SOL-USDT", "coinbase": "SOL-USD", "binance": "SOLUSDT"}}


class Book:
    def __init__(self):
        self.b, self.a = {}, {}

    def clear(self):
        self.b.clear(); self.a.clear()

    def set(self, side, p, q):
        d = self.b if side == 0 else self.a
        if q == 0.0:
            d.pop(p, None)
        else:
            d[p] = q

    def sample(self):
        if not self.b or not self.a:
            return None
        bp = np.fromiter(self.b.keys(), float); bq = np.fromiter(self.b.values(), float)
        ap = np.fromiter(self.a.keys(), float); aq = np.fromiter(self.a.values(), float)
        bb, ba = bp.max(), ap.min()
        mid = (bb + ba) / 2
        out = [bb, ba, bq[bp == bb][0] * bb + aq[ap == ba][0] * ba]
        for x in (0.001, 0.005, 0.01, 0.05):
            out.append((bp * bq)[bp >= mid * (1 - x)].sum() + (ap * aq)[ap <= mid * (1 + x)].sum())
        out.append(min(ap.max() - mid, mid - bp.min()) / mid)   # how far the stored book reaches (both sides)
        return out


def _events_bybit(path):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                m = json.loads(line)
                d = m["data"]
                yield m["ts"] / 1e3, m["type"] == "snapshot", [(0, float(p), float(q)) for p, q in d.get("b", [])] + [(1, float(p), float(q)) for p, q in d.get("a", [])]


def _events_okx(path):
    with tarfile.open(path) as t:
        f = t.extractfile(t.getmembers()[0])
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            m = json.loads(line)
            yield int(m["ts"]) / 1e3, m["action"] == "snapshot", [(0, float(x[0]), float(x[1])) for x in m.get("bids", [])] + [(1, float(x[0]), float(x[1])) for x in m.get("asks", [])]


def _events_coinbase(path):
    with gzip.open(path, "rt") as f:
        rd = csv.reader(f); next(rd)
        cur_ts, cur_snap, batch = None, False, []
        for r in rd:                       # exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount
            ts = int(r[2]) / 1e6; snap = r[4] == "true"
            if cur_ts is not None and (ts != cur_ts or snap != cur_snap):
                yield cur_ts, cur_snap, batch; batch = []
            cur_ts, cur_snap = ts, snap
            batch.append((0 if r[5] == "bid" else 1, float(r[6]), float(r[7])))
        if batch:
            yield cur_ts, cur_snap, batch


def book_stats(events, day_start, step=1.0, snap_complete=True):
    """snap_complete: every snapshot message is a whole book (Bybit, OKX); otherwise a snapshot spans many rows and
    the book is cleared only at its first row (Tardis).  step: sampling interval in seconds."""
    bk = Book(); n_upd = 0; samples = []; next_t = day_start + step; prev_snap = False
    last_ts = None; max_gap = 0.0; gaps5 = 0; n_snap = 0
    for ts, snap, lv in events:
        if last_ts is not None and ts - last_ts > max_gap:
            max_gap = ts - last_ts
        if last_ts is not None and ts - last_ts > 5.0:
            gaps5 += 1
        last_ts = ts
        if snap and not prev_snap:
            n_snap += 1
        while ts >= next_t:
            s = bk.sample()
            samples.append([next_t] + (s if s else [np.nan] * 8))
            next_t += step
        if snap and (snap_complete or not prev_snap):
            bk.clear()
        prev_snap = snap
        for side, p, q in lv:
            bk.set(side, p, q)
        n_upd += 1
    while next_t <= day_start + 86400:
        s = bk.sample(); samples.append([next_t] + (s if s else [np.nan] * 8)); next_t += step
    S = np.array(samples, float)
    ok = ~np.isnan(S[:, 1])
    row = {"updates": n_upd, "updates_per_s": n_upd / 86400, "sample_step_s": step, "max_gap_s": max_gap, "gaps_over_5s": gaps5,
           "snapshots": n_snap}
    if ok.sum() < 100 / step:
        row["error"] = "book empty"
        return row
    bb, ba = S[ok, 1], S[ok, 2]; mid = (bb + ba) / 2; spr = (ba - bb) / mid * 1e4
    reach = S[ok, 8]
    row.update(spread_bps_mean=float(spr.mean()), spread_bps_med=float(np.median(spr)), crossed_frac=float((spr < 0).mean()),
               top1_usd=float(np.nanmean(S[ok, 3])), book_reach_bps_med=float(np.median(reach) * 1e4))
    # a depth band is reported only from samples whose stored book reaches past it (Bybit 500/200 and OKX 400 levels
    # can be narrower than 10 bps); the share of such samples is kept so censoring is visible
    for col, x, name in ((4, 0.001, "depth_10bps_usd"), (5, 0.005, "depth_50bps_usd"), (6, 0.01, "depth_1pct_usd"), (7, 0.05, "depth_5pct_usd")):
        full = reach >= x
        row[name] = float(np.nanmean(S[ok, col][full])) if full.mean() >= 0.5 else np.nan
        row[name.replace("_usd", "_uncensored_frac")] = float(full.mean())
    row.update(
               mid_open=float(mid[0]), mid_close=float(mid[-1]), ret_bps=float(np.log(mid[-1] / mid[0]) * 1e4),
               book_coverage=float(ok.mean()))
    m1 = mid[::int(round(60 / step))]
    row["rv_1min_bps"] = float(np.sqrt((np.diff(np.log(m1)) ** 2).sum()) * 1e4)
    return row


def trade_stats(kind, path):
    n = 0; vol = 0.0
    with gzip.open(path, "rt") as f:
        rd = csv.reader(f); hdr = next(rd)
        if kind == "coinbase":             # exchange,symbol,timestamp,local_timestamp,id,side,price,amount
            for r in rd:
                n += 1; vol += float(r[6]) * float(r[7])
        else:                              # bybit: timestamp,symbol,side,size,price,...  spot: id,timestamp,price,volume,side,...
            ip, iq = (hdr.index("price"), hdr.index("size")) if "size" in hdr else (hdr.index("price"), hdr.index("volume"))
            for r in rd:
                n += 1; vol += float(r[ip]) * float(r[iq])
    return {"trades": n, "volume_usd": vol, "mean_trade_usd": vol / n if n else np.nan}


def binance_stats(path):
    with zipfile.ZipFile(path) as z:
        rows = list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8")))[1:]
    d1 = {}; d5 = {}
    for ts, pct, depth, notional in rows:
        k = ts
        if pct in ("-1", "1"):
            d1[k] = d1.get(k, 0.0) + float(notional)
        if pct in ("-5", "5"):
            d5[k] = d5.get(k, 0.0) + float(notional)
    return {"snapshots": len(d1), "depth_1pct_usd": float(np.mean(list(d1.values()))) if d1 else np.nan,
            "depth_5pct_usd": float(np.mean(list(d5.values()))) if d5 else np.nan}


def one(job):
    src, coin, d = job
    sym = PAIRS[coin][src]; ds = d.isoformat()
    day_start = (np.datetime64(ds) - np.datetime64("1970-01-01")) / np.timedelta64(1, "s")
    row = {"source": src, "pair": coin, "symbol": sym, "date": ds, "error": ""}
    try:
        if src in ("bybit", "bybit_spot"):
            base = RAW / src
            ob = sorted((base / "orderbook" / sym).glob(f"{ds}_{sym}_ob*.data.zip"))
            if not ob:
                return None
            row.update(book_stats(_events_bybit(ob[0]), day_start))
            tr = base / "trades" / sym / (f"{sym}{ds}.csv.gz" if src == "bybit" else f"{sym}_{ds}.csv.gz")
            if tr.exists():
                row.update(trade_stats("bybit", tr))
        elif src == "okx":
            p = RAW / "okx" / sym / f"{sym}-L2orderbook-400lv-{ds}.tar.gz"
            if not p.exists() or p.stat().st_size < 10000:
                return None
            row.update(book_stats(_events_okx(p), day_start))
        elif src == "coinbase":
            p = RAW / "tardis" / f"coinbase_incremental_book_L2_{ds}_{sym}.csv.gz"
            ver = (RAW / "tardis" / "_verified.txt").read_text().split()
            if p.name not in ver:
                return None
            row.update(book_stats(_events_coinbase(p), day_start, step=10.0, snap_complete=False))
            t = RAW / "tardis" / f"coinbase_trades_{ds}_{sym}.csv.gz"
            if t.name in ver:
                row.update(trade_stats("coinbase", t))
        elif src == "binance":
            p = RAW / "binance" / "bookDepth" / sym / f"{sym}-bookDepth-{ds}.zip"
            if not p.exists():
                return None
            row.update(binance_stats(p))
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


FIELDS_FIRST = ["source", "pair", "symbol", "date", "venue", "error"]


def run_incremental(out, jobs, fn, workers, key, part):
    """Append each finished row to OUT as one JSON line (resumable: keys already in OUT are skipped); --part i/n
    keeps every n-th job so that n jobs on different nodes share the work. tools/atlas_merge.py builds the CSV."""
    import json as _json
    i, n = (int(x) for x in part.split("/"))
    jobs = [j for k, j in enumerate(jobs) if k % n == i]
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(_json.loads(line)["_key"])
            except Exception:
                pass
    todo = [j for j in jobs if key(j) not in done]
    print(f"part {part}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(out, "a") as f:
        for j, r in zip(todo, ex.map(fn, todo, chunksize=1)):
            rec = {"_key": key(j), "_empty": r is None}
            if r is not None:
                rec.update({k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()})
            f.write(_json.dumps(rec) + "\n"); f.flush()
            if r is not None:
                print(" ".join(str(r.get(k, "")) for k in ("source", "venue", "pair", "symbol", "date", "error") if k in r), flush=True)


def main():
    """python -I tools/crypto_atlas.py OUT.jsonl [--workers 6] [--days first|first+mid] [--part i/n]"""
    args = sys.argv[1:]
    workers, mode, part = 6, "first", "0/1"
    for flag in ("--workers", "--days", "--part"):
        if flag in args:
            k = args.index(flag); v = args[k + 1]; del args[k:k + 2]
            workers, mode, part = (int(v), mode, part) if flag == "--workers" else ((workers, v, part) if flag == "--days" else (workers, mode, v))
    out = Path(args[0]); out.parent.mkdir(parents=True, exist_ok=True)
    days = []
    d = date(2023, 1, 1)
    while d <= date.today() - timedelta(days=1):
        if d.day == 1 or (mode == "first+mid" and d.day == 15):
            days.append(d)
        d += timedelta(days=1)
    jobs = [(s, c, d) for d in days for c in PAIRS for s in ("bybit", "bybit_spot", "okx", "coinbase", "binance")]
    run_incremental(out, jobs, one, workers, lambda j: f"{j[0]}|{j[1]}|{j[2].isoformat()}", part)

if __name__ == "__main__":
    main()
