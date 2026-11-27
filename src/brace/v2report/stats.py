"""BRACE v2 statistics (configs/v2_prereg.yaml).

Seed-level comparisons (as in BRACE_N25): per-seed mean cost and CVaR95 over that seed's episodes; difference of group
means with a percentile bootstrap (independent resampling of the two groups), Welch t, Holm.
Single fixed policies (schedules): paired episode bootstrap on common random numbers and Wilcoxon signed-rank.
Day-level analysis (Agarwal et al. 2021, "Deep RL at the edge of the statistical precipice"): interquartile mean (IQM)
over (task, seed) scores with stratified bootstrap intervals, probability of improvement, performance profiles;
hierarchical bootstrap over days and seeds (Henderson et al. 2018 on seed variance).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

ALPHA = 0.95


def cvar(x, a=ALPHA):
    x = np.sort(np.asarray(x, float))
    k = max(1, int(np.ceil((1 - a) * len(x))))
    return float(x[-k:].mean())


def per_seed(df, measure="mean"):
    """{seed_run_id: value} from an episode frame of one method (several run ids = seeds)."""
    f = (lambda c: float(np.mean(c))) if measure == "mean" else cvar
    return {r: f(g.is_hs.values) for r, g in df.groupby("run_id")}


def boot_diff(a, b, n=10000, seed=0):
    """Percentile bootstrap of mean(a) - mean(b), groups resampled independently. a or b may have one value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    ra = a[rng.integers(0, len(a), (n, len(a)))].mean(1) if len(a) > 1 else np.full(n, a.mean())
    rb = b[rng.integers(0, len(b), (n, len(b)))].mean(1) if len(b) > 1 else np.full(n, b.mean())
    d = ra - rb
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def welch_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) > 1 and len(b) > 1:
        return float(sps.ttest_ind(a, b, equal_var=False).pvalue)
    x, c = (a, b.mean()) if len(a) > 1 else (b, a.mean())     # one fixed value: one-sample t on the other group
    if len(x) < 2 or np.std(x) == 0:
        return float("nan")
    return float(sps.ttest_1samp(x, c).pvalue)


def paired_episode(x, y, n=10000, seed=0, measure="mean", a=ALPHA):
    """Paired bootstrap of measure(x) - measure(y) over episodes (common random numbers: x[i], y[i] same draw)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) == len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    if measure == "mean":
        d = x[idx].mean(1) - y[idx].mean(1)
        est = x.mean() - y.mean()
    else:
        d = np.array([cvar(x[i], a) - cvar(y[i], a) for i in idx[: min(n, 2000)]])
        est = cvar(x, a) - cvar(y, a)
    p = float(sps.wilcoxon(x, y).pvalue) if measure == "mean" and np.any(x != y) else float("nan")
    if measure != "mean":     # two-sided bootstrap p for the tail measure
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return float(est), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), p


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = ~np.isnan(ps)
    idx = np.argsort(np.where(ok, ps, np.inf))
    m = ok.sum()
    run = 0.0
    for r, i in enumerate(idx[:m]):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def outcome(d, lo, hi, p_holm, practical=0.10):
    if hi < 0 and p_holm < 0.05:
        return "Better"
    if lo > 0 and p_holm < 0.05:
        return "Worse"
    if hi < practical:
        return "No clear difference" if lo < 0 else "Not worse"
    return "Inconclusive"


# ------------------------------------------------------------------ day-level (tasks) analysis
def iqm(x):
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def stratified_boot(scores: np.ndarray, stat=iqm, n=5000, seed=0):
    """scores [tasks, seeds]; resample seeds with replacement within every task (Agarwal et al. 2021)."""
    rng = np.random.default_rng(seed)
    T, S = scores.shape
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, S, (T, S))
        vals[i] = stat(np.take_along_axis(scores, idx, 1))
    return float(stat(scores)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def prob_improvement(x: np.ndarray, y: np.ndarray, n=2000, seed=0):
    """P(X < Y) (lower cost is better) averaged over tasks; x, y [tasks, seeds]; stratified bootstrap interval."""
    def pi(a, b):
        return float(np.mean([np.mean(a[t][:, None] < b[t][None, :]) + 0.5 * np.mean(a[t][:, None] == b[t][None, :])
                              for t in range(a.shape[0])]))
    rng = np.random.default_rng(seed)
    est = pi(x, y)
    vals = []
    for _ in range(n):
        ix = rng.integers(0, x.shape[1], x.shape)
        iy = rng.integers(0, y.shape[1], y.shape)
        vals.append(pi(np.take_along_axis(x, ix, 1), np.take_along_axis(y, iy, 1)))
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def performance_profile(scores: np.ndarray, taus: np.ndarray):
    """Fraction of (task, seed) normalised scores <= tau (lower is better), for every tau."""
    s = np.asarray(scores, float).ravel()
    return np.array([(s <= t).mean() for t in taus])


def hierarchical_diff(x: np.ndarray, y: np.ndarray, n=10000, seed=0):
    """mean(x) - mean(y) with a two-level bootstrap: days (tasks) with replacement, then seeds within each method.
    x, y [tasks, seeds] (seeds of the two methods are independent)."""
    rng = np.random.default_rng(seed)
    T = x.shape[0]
    est = float(x.mean() - y.mean())
    vals = np.empty(n)
    for i in range(n):
        t = rng.integers(0, T, T)
        xs = np.take_along_axis(x[t], rng.integers(0, x.shape[1], (T, x.shape[1])), 1)
        ys = np.take_along_axis(y[t], rng.integers(0, y.shape[1], (T, y.shape[1])), 1)
        vals[i] = xs.mean() - ys.mean()
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def spearman_boot(x, y, n=10000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    est = float(sps.spearmanr(x, y).correlation)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 2:
            vals.append(sps.spearmanr(x[i], y[i]).correlation)
    return est, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
