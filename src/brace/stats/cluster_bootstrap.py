"""Day-clustered bootstrap of per-run mean and upper-tail execution cost."""
import numpy as np
import torch


def day_bootstrap(costs, day, seed, n_resamples=10000, device="cpu", batch_size=32):
    """Return [resample, run] means and CVaR95 on identical resampled days.

    Sort each run once. A day drawn m times contributes m copies of each of its
    episodes. Only the copies inside the worst ceil(n/20) count toward CVaR.
    The same NumPy day draws as the reference implementation couple all runs.
    """
    costs = np.asarray(costs, dtype=np.float64)
    day = np.asarray(day)
    if (costs.ndim != 2 or not costs.size or day.shape != (costs.shape[1],)
            or not np.isfinite(costs).all() or not np.isfinite(day).all()):
        raise ValueError("expected finite [run, episode] costs and one day per episode")
    if n_resamples < 1 or batch_size < 1:
        raise ValueError("resample and batch counts must be positive")
    days, index = np.unique(day, return_inverse=True)
    desc = np.argsort(costs, axis=1)[:, ::-1]
    values = torch.as_tensor(np.take_along_axis(costs, desc, axis=1), device=device)
    day_ids = torch.as_tensor(index[desc], device=device)
    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, costs.shape[0]))
    tails = np.empty_like(means)
    for start in range(0, n_resamples, batch_size):
        count = min(batch_size, n_resamples - start)
        draw = rng.integers(len(days), size=(count, len(days)))
        offsets = len(days) * np.arange(count)[:, None]
        counts = np.bincount((draw + offsets).ravel(), minlength=count * len(days)).reshape(count, -1)
        weights = torch.as_tensor(counts, device=device)[:, day_ids]
        cumulative = weights.cumsum(-1)
        totals = cumulative[:, :, -1:]
        k = (totals + 19) // 20
        in_tail = torch.minimum(weights, (k - (cumulative - weights)).clamp_min(0))
        sl = slice(start, start + count)
        means[sl] = ((values * weights).sum(-1) / totals.squeeze(-1)).cpu().numpy()
        tails[sl] = ((values * in_tail).sum(-1) / k.squeeze(-1)).cpu().numpy()
    return means, tails
