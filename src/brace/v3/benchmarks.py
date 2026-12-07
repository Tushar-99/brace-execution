"""BRACE v3 W3a: execution benchmarks beyond the arrival price (PLAN_V3.md).

For a completed sell of Q units, the arrival cost in half-spreads is is_hs = 2 * sum_f v_f (p0 - p_f) / Q (coarse ticks,
brace.sim.env). Against a benchmark price b the cost is 2 * sum_f v_f (b - p_f) / Q = is_hs - 2 (p0 - b): the stored
arrival cost minus an episode term that does not depend on the policy. The benchmarks come from the episode's recorded
replay window (same for every policy):

  vwap : volume-weighted price of the recorded market orders during the execution horizon [burn-in, burn-in + T]
         (market sells at the best bid = reference - 1/2, market buys at the best ask = reference + 1/2, coarse ticks;
         hidden executions carry no price in the record and are left out);
  twap : time-weighted reference price over the horizon;
  close: reference price at the end of the horizon.
Mirrored buy windows (review_A13 x1_mirror) negate prices and swap sides, so the same formulas give the buy-side cost.
"""
from __future__ import annotations

import numpy as np


def window_benchmarks(win: dict, T: np.ndarray, burn_in: float, K: int = 3) -> dict:
    B = len(win["start"])
    m_bid, m_ask = 4 * K, 4 * K + 1                    # brace.data.lobster.type_index("M", side, 1, K)
    out = {k: np.full(B, np.nan) for k in ("p0", "vwap", "twap", "close", "mkt_volume")}
    for b in range(B):
        s0, s1 = int(win["start"][b]), int(win["end"][b])
        t, j, v, p = win["t"][s0:s1].astype(np.float64), win["j"][s0:s1], win["v"][s0:s1].astype(np.float64), \
            win["p"][s0:s1].astype(np.float64)
        pre = np.concatenate([[0.0], p[:-1]])              # reference price before each event
        h0, h1 = burn_in, burn_in + float(T[b])
        k0 = np.searchsorted(t, h0, side="right") - 1
        p0 = p[k0] if k0 >= 0 else 0.0
        k1 = np.searchsorted(t, h1, side="right") - 1
        out["p0"][b], out["close"][b] = p0, (p[k1] if k1 >= 0 else 0.0)
        inh = (t >= h0) & (t < h1)
        mb, ma = inh & (j == m_bid), inh & (j == m_ask)
        vol = v[mb].sum() + v[ma].sum()
        out["mkt_volume"][b] = vol
        if vol > 0:
            out["vwap"][b] = (np.dot(v[mb], pre[mb] - 0.5) + np.dot(v[ma], pre[ma] + 0.5)) / vol
        # time-weighted reference price over [h0, h1]: piecewise constant between events
        cut = t[inh]
        lv = np.concatenate([[p0], p[inh]])
        edges = np.concatenate([[h0], cut, [h1]])
        out["twap"][b] = float(np.dot(lv, np.diff(edges)) / (h1 - h0))
    return out


def benchmark_costs(is_hs: np.ndarray, bm: dict) -> dict:
    """Per-order cost (hs) against each benchmark; NaN where the benchmark is undefined (no market trade)."""
    return {"arrival": is_hs.astype(np.float64),
            **{k: is_hs - 2.0 * (bm["p0"] - bm[k]) for k in ("vwap", "twap", "close")}}
