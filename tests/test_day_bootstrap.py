import numpy as np
import pytest
import torch
from brace.stats.cluster_bootstrap import day_bootstrap


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_weighted_tail_matches_explicit_day_resampling(device):
    days = np.repeat([9, 14, 23, 39], [1, 5, 17, 4])
    costs = np.random.default_rng(8).integers(-7, 5, (3, len(days))).astype(float)
    means, tails = day_bootstrap(costs, days, 319, 75, device=device, batch_size=7)
    rng = np.random.default_rng(319)
    for i in range(len(tails)):
        draw = rng.choice(np.unique(days), 4, replace=True)
        x = costs[:, np.concatenate([np.flatnonzero(days == d) for d in draw])]
        k = int(np.ceil(x.shape[1] * .05))
        np.testing.assert_allclose(means[i], x.mean(1), atol=1e-15)
        np.testing.assert_allclose(tails[i], np.sort(x)[:, -k:].mean(1), atol=1e-15)
