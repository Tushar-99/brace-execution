"""v3 W4b (PLAN_V3.md): how fast does bid depth refill after a large market sell? Raw 10-level books of the fresh IEX
days (every 5th day), fixed absolute price band, so the coarse reference price cannot re-centre the measurement.

For every large market sell (executions of visible bids at one timestamp, aggregated; size in the stock-day's top 10 %)
the bid volume in the band [best bid before - 9 ticks, best bid before] is read just before the sell (D_pre) and at
t + tau; deficit(tau) = (D_pre - D(t + tau)) / D_pre. The same at random times (control, same count per stock-day)
gives the drift without a sell. Half-life: first tau where the mean excess deficit (sell - control) falls to half of
its value at tau = 0+ (linear interpolation).

  python resilience.py TICKER  -> brace_v3/out/W4b/res_<TICKER>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path("/wd/users/s24124/brace_v3/out/W4b")
TAUS = np.array([0.0, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300])


def band_depth(ob, rows, lo_px, hi_px, levels=10):
    d = np.zeros(len(rows))
    for j in range(levels):
        bp, bs = ob[rows, 4 * j + 2], ob[rows, 4 * j + 3]
        d += np.where((bp >= lo_px) & (bp <= hi_px) & (bs > 0), bs, 0.0)
    return d


def main(tk):
    from fresh_build import DAYS_JSON, market_cfg
    from brace.data.itch import read_day
    days = json.load(open(DAYS_JSON))["days"][::5]
    cfg = market_cfg(days)
    dcfg = cfg["data"]
    rng = np.random.default_rng(7)
    S, C, n_ev = [], [], 0
    for d in cfg["data"]["days"]:
        try:
            m, ob = read_day(tk, d["date"], dcfg)
        except FileNotFoundError:
            continue
        t = m["time"].values
        lo_t, hi_t = 34200 + 900, 57600 - 900 - TAUS[-1]
        ex = (m["type"].values == 4) & (m["dir"].values == 1)              # visible bid executed = market sell
        idx = np.flatnonzero(ex & (t >= lo_t) & (t <= hi_t))
        if len(idx) < 20:
            continue
        # aggregate executions at the same timestamp into one market order
        first = np.r_[True, np.diff(t[idx]) > 0]
        grp = np.cumsum(first) - 1
        size = np.bincount(grp, weights=m["size"].values[idx])
        start = idx[first]
        big = start[size >= np.quantile(size, 0.9)]
        ctrl = np.searchsorted(t, rng.uniform(lo_t, hi_t, len(big)))
        for rows, store in ((big, S), (ctrl, C)):
            pre = np.maximum(rows - 1, 0)
            bb = ob[pre, 2]                                               # best bid before (price * 1e4)
            tick = dcfg["tick"] * 1e4
            lo_px, hi_px = bb - 9 * tick, bb
            dpre = band_depth(ob, pre, lo_px, hi_px)
            ok = dpre > 0
            cur = []
            for tau in TAUS:
                r = np.searchsorted(t, t[rows] + (tau if tau > 0 else 1e-9), side="right") - 1
                cur.append(band_depth(ob, r, lo_px, hi_px))
            defi = (dpre[None, :] - np.array(cur)) / np.where(ok, dpre, 1.0)[None, :]
            store.append(defi[:, ok])
        n_ev += len(big)
    S, C = np.concatenate(S, 1), np.concatenate(C, 1)
    ms, mc = S.mean(1), C.mean(1)
    exc = ms - mc
    half = None
    if exc[0] > 0:
        below = np.flatnonzero(exc <= exc[0] / 2)
        if len(below):
            k = below[0]
            half = float(TAUS[k - 1] + (exc[k - 1] - exc[0] / 2) / (exc[k - 1] - exc[k]) * (TAUS[k] - TAUS[k - 1])) if k > 0 else 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"ticker": tk, "days": len(days), "events": int(n_ev), "taus": TAUS.tolist(), "deficit_sell": ms.tolist(),
           "deficit_control": mc.tolist(), "excess": exc.tolist(), "half_life_s": half}
    (OUT / f"res_{tk}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("ticker", "events", "half_life_s")}), [round(x, 3) for x in exc])


if __name__ == "__main__":
    main(sys.argv[1])
