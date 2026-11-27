"""Statistical validation (PDF 5F): seed-level inference, bootstrap CIs, tests, effect sizes,
multiple-comparison corrections, non-inferiority, constraint satisfaction, AUROC with DeLong CIs."""
from __future__ import annotations

import numpy as np
from scipy import stats as ss


# ----------------------------------------------------------------------------- summaries
def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def cvar(x, alpha=0.95):
    x = np.sort(np.asarray(x, float))
    k = int(np.floor(alpha * len(x)))
    return float(x[k:].mean())


def bootstrap_ci(x, stat=np.mean, n=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if len(x) < 2:
        v = float(stat(x)) if len(x) else float("nan")
        return v, v, v
    idx = rng.integers(0, len(x), (n, len(x)))
    bs = np.array([stat(x[i]) for i in idx]) if stat not in (np.mean,) else x[idx].mean(1)
    return float(stat(x)), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def stratified_bootstrap(per_seed: list, stat=np.mean, n=2000, seed=0):
    """Two-level bootstrap: resample seeds, then episodes within each seed (PDF 5F.4)."""
    rng = np.random.default_rng(seed)
    S = len(per_seed)
    out = []
    for _ in range(n):
        ss_ = rng.integers(0, S, S)
        vals = []
        for s in ss_:
            x = np.asarray(per_seed[s])
            vals.append(x[rng.integers(0, len(x), len(x))])
        out.append(stat(np.concatenate(vals)))
    pooled = stat(np.concatenate([np.asarray(p) for p in per_seed]))
    return float(pooled), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ----------------------------------------------------------------------------- tests
def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    t, p = ss.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def mannwhitney(a, b):
    try:
        u, p = ss.mannwhitneyu(a, b, alternative="two-sided")
        return float(u), float(p)
    except ValueError:
        return float("nan"), float("nan")


def wilcoxon(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan"), 1.0
    try:
        w, p = ss.wilcoxon(d)
        return float(w), float(p)
    except ValueError:
        return float("nan"), float("nan")


def friedman(*groups):
    try:
        s, p = ss.friedmanchisquare(*groups)
        return float(s), float(p)
    except ValueError:
        return float("nan"), float("nan")


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m = ok.sum()
    running = 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def bh(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return out
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = q[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ----------------------------------------------------------------------------- effect sizes
def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return 0.0
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (na + nb) - 9)))


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = (a[:, None] > b[None, :]).mean()
    lt = (a[:, None] < b[None, :]).mean()
    return float(gt - lt)


def prob_improvement(a, b):
    """P(X_a < X_b) for costs (lower is better), ties count 1/2 (Agarwal et al. 2021)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a[:, None] < b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def tost(a, b, margin):
    """Non-inferiority / equivalence of mean(a) - mean(b) within +-margin (Welch TOST)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return 0.0 if abs(d) < margin else 1.0
    df = se ** 4 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
    p1 = 1 - ss.t.cdf((d + margin) / se, df)
    p2 = ss.t.cdf((d - margin) / se, df)
    return float(max(p1, p2))


def noninferiority(a, b, margin):
    """H0: mean(a) - mean(b) >= margin (a is a cost; a not worse than b by more than margin)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return 0.0 if d < margin else 1.0
    return float(ss.norm.cdf((d - margin) / se))


def cvar_upper_bound(x, alpha=0.95, n=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = [cvar(x[rng.integers(0, len(x), len(x))], alpha) for _ in range(n)]
    return float(np.percentile(bs, 100 * level))


# ----------------------------------------------------------------------------- AUROC (DeLong)
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def auroc_delong(y, s):
    """AUROC with DeLong variance -> (auc, lo, hi)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return float("nan"), float("nan"), float("nan")
    tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1 - (tz[m:] - ty) / m
    var = np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n if m > 1 and n > 1 else 0.0
    se = np.sqrt(max(var, 0))
    return float(auc), float(max(0, auc - 1.96 * se)), float(min(1, auc + 1.96 * se))


def practical_threshold(half_spread_bps, best_mean_bps, cfg_eval):
    p = cfg_eval["practical"]
    return max(p["half_spread_frac"] * half_spread_bps, p["best_mean_frac"] * abs(best_mean_bps))
