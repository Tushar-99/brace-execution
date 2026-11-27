"""Queue-reactive (QR) calibration, Huang, Lehalle & Rosenbaum (2015).

lambda^{type}_i(n) = #events of `type` at queue i while its size was n  /  time queue i spent at n,
with bid/ask pooled (symmetry). Sparse states are pooled into adjacent bins until each bin
holds at least `min_events` events (PDF 7.5 'recovery test' checks simulated vs calibrated).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from brace.data.lobster import type_index


def _durations(ev: pd.DataFrame) -> np.ndarray:
    """Time each row's PRE-state was in force: t_m - t_{m-1} (0 for the first row)."""
    t = ev["t"].values
    d = np.r_[0.0, np.diff(t)]
    d[d < 0] = 0.0
    return d


def _pool_rates(counts: np.ndarray, times: np.ndarray, min_events: int = 30, min_time: float = 5.0):
    """Merge adjacent n-bins (from the top) until each pooled bin has enough data."""
    n = len(counts)
    rate = np.zeros(n)
    i = n - 1
    # walk from high n downward, accumulate
    groups = []
    cur = []
    c_acc = t_acc = 0.0
    for j in range(n - 1, -1, -1):
        cur.append(j)
        c_acc += counts[j]
        t_acc += times[j]
        if (c_acc >= min_events and t_acc >= min_time) or j == 0:
            groups.append((cur, c_acc, t_acc))
            cur, c_acc, t_acc = [], 0.0, 0.0
    if cur:
        groups.append((cur, c_acc, t_acc))
    for g, c, tt in groups:
        r = c / tt if tt > 0 else 0.0
        for j in g:
            rate[j] = r
    return rate


def calibrate_qr(ev: pd.DataFrame, K: int, n_max: int, size_max: int, split: str = "train") -> dict:
    sub = ev[ev["split"] == split].reset_index(drop=True)
    dur = _durations(sub)
    # durations crossing a gap > 5s within the split are kept (true inactivity)
    nT = 4 * K + 2
    lam = np.zeros((nT, n_max + 1))
    time_at = np.zeros((K, n_max + 1))       # pooled over sides, per level
    for i in range(K):
        for s in (0, 1):
            col = f"n{s * K + i}"
            n = np.clip(sub[col].values, 0, n_max)
            time_at[i] += np.bincount(n, weights=dur, minlength=n_max + 1)
    counts = np.zeros((nT, n_max + 1))
    qr = sub[sub["tix"] >= 0]
    tix = qr["tix"].values
    for j in range(nT):
        m = tix == j
        if not m.any():
            continue
        if j < 2 * K:              # L
            s, i = divmod(j, K)
        elif j < 4 * K:            # C
            s, i = divmod(j - 2 * K, K)
        else:                      # M at best queue of side s
            s, i = j - 4 * K, 0
        n = np.clip(qr.loc[m, f"n{s * K + i}"].values, 0, n_max)
        counts[j] += np.bincount(n, minlength=n_max + 1)
    # pool sides: type (kind, level) shares bid/ask
    pooled = np.zeros_like(lam)
    for kind_off in (0, 2 * K):
        for i in range(K):
            c = counts[kind_off + i] + counts[kind_off + K + i]
            t = 2.0 * 0 + time_at[i]                 # time_at already sums both sides
            r = _pool_rates(c, t)
            pooled[kind_off + i] = r
            pooled[kind_off + K + i] = r
    cM = counts[4 * K] + counts[4 * K + 1]
    rM = _pool_rates(cM, time_at[0])
    pooled[4 * K] = rM
    pooled[4 * K + 1] = rM
    # cannot cancel an empty queue
    pooled[2 * K:4 * K, 0] = 0.0
    lam = pooled

    # invariant (time-weighted) distributions per level, for redraws after price moves
    inv = time_at / np.maximum(time_at.sum(1, keepdims=True), 1e-12)
    # distribution of the new best queue right after a reference-price move
    # the side that opens a NEW level: new bid1 after an up-move, new ask1 after a down-move
    up = sub[sub["dpref"] > 0]
    dn = sub[sub["dpref"] < 0]
    post_best = np.r_[up["np0"].values, dn[f"np{K}"].values]
    post_best = np.clip(post_best, 0, n_max)
    inv_after_move = np.bincount(post_best, minlength=n_max + 1).astype(float)
    inv_after_move = (inv_after_move + 1e-3) / (inv_after_move + 1e-3).sum()

    # size pmfs over the global size bins per kind L, C, M
    from brace.data.lobster import N_SIZE_BINS
    size_pmf = np.zeros((3, N_SIZE_BINS))
    for k, kd in enumerate(["L", "C", "M"]):
        b = qr.loc[qr["kind"] == kd, "sbin"].values
        size_pmf[k] = np.bincount(b, minlength=N_SIZE_BINS) + 1e-6
        size_pmf[k] /= size_pmf[k].sum()

    theta_direct = estimate_theta(sub, K)
    T_total = float(dur.sum())
    # realised variance of p_ref (in w units) per second, at 60s sampling
    rv = realised_pref_var(sub, 60.0)
    # median best-queue size (time weighted) for the stationarity correction
    cdf1 = np.cumsum(inv[0])
    n_med = float(max(1, np.searchsorted(cdf1, 0.5)))
    return {"lam": lam, "counts": counts, "n_med": n_med, "time_at": time_at, "inv": inv,
            "inv_after_move": inv_after_move, "size_pmf": size_pmf,
            "theta_direct": theta_direct, "rv_per_sec": rv, "T": T_total,
            "event_rate": float(len(qr) / T_total)}


def estimate_theta(sub: pd.DataFrame, K: int) -> float:
    """P(p_ref moves in the depletion direction before the best queue is refilled)."""
    n_b = sub["n0"].values
    n_a = sub[f"n{K}"].values
    np_b = sub["np0"].values
    np_a = sub[f"np{K}"].values
    dp = sub["dpref"].values
    moved = total = 0
    N = len(sub)
    for side, pre, post, sgn in ((0, n_b, np_b, -1), (1, n_a, np_a, +1)):
        idx = np.where((pre > 0) & (post == 0))[0]
        for m in idx:
            if dp[m] != 0:
                moved += int(np.sign(dp[m]) == sgn)
                total += 1
                continue
            for k in range(m + 1, min(m + 2000, N)):
                if dp[k] != 0:
                    moved += int(np.sign(dp[k]) == sgn)
                    total += 1
                    break
                post_k = np_b[k] if side == 0 else np_a[k]
                if post_k > 0:
                    total += 1
                    break
    return moved / max(total, 1)


def realised_pref_var(sub: pd.DataFrame, step: float) -> float:
    if "w_d" in sub and "day" in sub:
        # v2: within each day only and in that day's coarse ticks (p_ref / w_d), pooled over days. Over the continuous
        # axis the step from one day's close to the next day's open (days months or years apart in v2) would dominate
        # the variance, and raw ticks are not comparable across days with different coarse ticks.
        d2, n = 0.0, 0
        for _, g in sub.groupby("day", sort=False):
            t = g["t"].values
            if len(t) < 3:
                continue
            p = (g["pref_pre"].values + g["dpref"].values) / g["w_d"].values
            grid = np.arange(t[0], t[-1], step)
            idx = np.searchsorted(t, grid, side="right") - 1
            idx = idx[idx >= 0]
            dp = np.diff(p[idx])
            d2 += float(np.sum(dp ** 2)); n += len(dp)
        return d2 / max(n, 1) / step
    t = sub["t"].values
    p = (sub["pref_pre"].values + sub["dpref"].values)
    grid = np.arange(t[0], t[-1], step)
    idx = np.searchsorted(t, grid, side="right") - 1
    idx = idx[idx >= 0]
    return float(np.var(np.diff(p[idx])) / step)
