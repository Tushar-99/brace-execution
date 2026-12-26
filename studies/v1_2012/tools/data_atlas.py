"""Data atlas, equities: one row of order-book statistics per (venue, symbol, day) from LOBSTER-format files written
by tools/itch_to_lobster.py (Nasdaq, BX, PSX, IEX, CHI-X Canada), all measured the same way over 09:30-16:00.

  python -I tools/data_atlas.py OUT.jsonl VENUE=DIR [VENUE=DIR ...] [--workers 4] [--part i/n]   (then tools/atlas_merge.py)
  e.g. python -I tools/data_atlas.py data/atlas/equities.csv nasdaq=data/itch/lobster bx=data/itch_bx/lobster

Columns (time-weighted means use the time until the next event as the weight; "two-sided" = both best quotes exist):
  events, events_per_s, n_add, n_partial_cancel, n_delete, n_exec_visible, n_exec_hidden, n_halt,
  order_to_trade (adds per visible execution), cancel_to_add, exec_shares, exec_notional, hidden_shares,
  hidden_share (hidden / all executed shares), mean_trade_shares,
  two_sided_frac, locked_frac (spread 0), crossed_frac (spread < 0),
  spread_ticks_tw / spread_bps_tw (time-weighted mean, two-sided), spread_ticks_med, one_tick_frac,
  depth1_shares_tw (best bid + best ask size), depth5_notional_tw / depth10_notional_tw (both sides, price x size),
  mid_open, mid_close, ret_bps (close vs open), rv_1min_bps (sqrt of the summed squared 1-minute mid log returns),
  mid_changes, intraday_events_* (13 half-hour buckets), checks (from the reconstruction).
Tick: 0.01 for prices >= 1, 0.0001 below (US Reg NMS; Canada uses 0.005 below 1, flagged by the venue column).
"""
import sys
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

T0, T1 = 34200.0, 57600.0
# US early closes (13:00 New York) among the days we hold; after 13:00 only the post-market session runs
HALF_DAYS = {"2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26", "2024-07-03", "2024-11-29",
             "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}
ASK_DUMMY, BID_DUMMY = 9999999999, -9999999999


def one(args):
    venue, path = args
    sym, date = path.name.split("_")[0], path.name.split("_")[1]
    try:
        z = np.load(path)
        t, typ, size, price, ob = z["time"], z["type"], z["size"], z["price"], z["ob"]
        checks = " ".join(str(c) for c in z["checks"])
    except Exception as e:                       # unreadable file: report it, never skip silently
        return {"venue": venue, "symbol": sym, "date": date, "error": repr(e)[:200]}
    T1 = 46800.0 if (date in HALF_DAYS and venue != "chix") else 57600.0
    keep = t <= T1
    if not keep.all():
        t, typ, size, price, ob = t[keep], typ[keep], size[keep], price[keep], ob[keep]
    n = len(t)
    row = {"venue": venue, "symbol": sym, "date": date, "events": n, "checks": checks, "error": "", "session_end": "13:00" if T1 < 57600 else "16:00"}
    if n < 10:
        row["error"] = "fewer than 10 events"
        return row
    dur = np.diff(np.append(t, T1)).clip(min=0)
    row["events_per_s"] = n / (T1 - T0)
    for k, name in ((1, "n_add"), (2, "n_partial_cancel"), (3, "n_delete"), (4, "n_exec_visible"), (5, "n_exec_hidden"), (7, "n_halt")):
        row[name] = int((typ == k).sum())
    vis, hid = typ == 4, typ == 5
    row["order_to_trade"] = row["n_add"] / max(row["n_exec_visible"], 1)
    row["cancel_to_add"] = (row["n_partial_cancel"] + row["n_delete"]) / max(row["n_add"], 1)
    row["exec_shares"] = int(size[vis].sum())
    row["exec_notional"] = float((size[vis] * price[vis] / 1e4).sum())
    row["hidden_shares"] = int(size[hid].sum())
    tot = row["exec_shares"] + row["hidden_shares"]
    row["hidden_share"] = row["hidden_shares"] / tot if tot else np.nan
    row["mean_trade_shares"] = row["exec_shares"] / max(row["n_exec_visible"], 1)
    ap, a_s, bp, b_s = ob[:, 0], ob[:, 1], ob[:, 2], ob[:, 3]
    two = (ap != ASK_DUMMY) & (bp != BID_DUMMY)
    W = dur.sum()
    row["two_sided_frac"] = float(dur[two].sum() / W) if W else np.nan
    if two.any():
        w = dur[two]; Wt = w.sum() or 1.0
        spr = (ap[two] - bp[two]) / 1e4
        mid = (ap[two] + bp[two]) / 2e4
        tick = np.where(mid >= 1.0, 0.01, 0.0001)
        st = spr / tick
        row["locked_frac"] = float(w[spr == 0].sum() / Wt)
        row["crossed_frac"] = float(w[spr < 0].sum() / Wt)
        row["spread_ticks_tw"] = float((st * w).sum() / Wt)
        row["spread_bps_tw"] = float((spr / mid * 1e4 * w).sum() / Wt)
        order = np.argsort(st); cw = np.cumsum(w[order])
        row["spread_ticks_med"] = float(st[order][np.searchsorted(cw, Wt / 2)]) if len(cw) else np.nan
        row["one_tick_frac"] = float(w[np.isclose(st, 1)].sum() / Wt)
        row["depth1_shares_tw"] = float(((a_s[two] + b_s[two]) * w).sum() / Wt)
        for L in (5, 10):
            notional = np.zeros(two.sum())
            for lv in range(L):
                p_a, s_a, p_b, s_b = ob[two, 4 * lv], ob[two, 4 * lv + 1], ob[two, 4 * lv + 2], ob[two, 4 * lv + 3]
                notional += np.where(p_a != ASK_DUMMY, p_a * s_a, 0) / 1e4 + np.where(p_b != BID_DUMMY, p_b * s_b, 0) / 1e4
            row[f"depth{L}_notional_tw"] = float((notional * w).sum() / Wt)
        tt, mm = t[two], mid
        row["mid_open"], row["mid_close"] = float(mm[0]), float(mm[-1])
        row["ret_bps"] = float(np.log(mm[-1] / mm[0]) * 1e4)
        grid = np.arange(T0, T1 + 1, 60.0)
        idx = np.searchsorted(tt, grid, side="right") - 1
        ok = idx >= 0
        m1 = mm[idx[ok]]
        r = np.diff(np.log(m1))
        row["rv_1min_bps"] = float(np.sqrt((r ** 2).sum()) * 1e4)
        row["mid_changes"] = int((np.diff(mm) != 0).sum())
    b = np.clip(((t - T0) // 1800).astype(int), 0, 12)
    cnt = np.bincount(b, minlength=13)
    for i in range(13):
        row[f"intraday_events_{i:02d}"] = int(cnt[i])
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
    """python -I tools/data_atlas.py OUT.jsonl VENUE=DIR [...] [--workers 4] [--part i/n]"""
    args = sys.argv[1:]
    workers, part = 4, "0/1"
    for flag in ("--workers", "--part"):
        if flag in args:
            k = args.index(flag); v = args[k + 1]; del args[k:k + 2]
            if flag == "--workers":
                workers = int(v)
            else:
                part = v
    out = Path(args[0]); out.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in args[1:]:
        venue, d = spec.split("=", 1)
        jobs += [(venue, p) for p in sorted(Path(d).glob("*_lob10.npz"))]
    run_incremental(out, jobs, one, workers, lambda j: f"{j[0]}|{j[1].name}", part)

if __name__ == "__main__":
    main()
