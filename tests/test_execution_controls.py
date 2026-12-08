from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from brace.v3.execution import ReplayLimits, child_decision, paced_child, residual_depth, walk_depth


def test_frozen_draws_preserve_order_sizes_and_asset_order(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/v3"))
    from execution_audit import frozen_draws

    next_size = torch.nextafter(torch.tensor(.001), torch.tensor(1.))
    sizes = torch.stack([torch.tensor(.001), next_size])
    path = tmp_path / "draws.parquet"
    pd.DataFrame({"asset": ["A", "B"], "T": [180, 360], "q_frac": sizes.numpy(),
                  "kappa": [.5, .5], "eval_set": ["test", "test"]}).to_parquet(path)
    env = SimpleNamespace(tab=SimpleNamespace(names=["B", "A"]), asset=torch.tensor([1, 0]))
    horizon, size, budget = frozen_draws(path, env, {"name": "test"}, .5)
    assert torch.equal(size, sizes)
    assert horizon.tolist() == [180, 360] and budget.tolist() == [.5, .5]
    env.asset = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="match this replay batch"):
        frozen_draws(path, env, {"name": "test"}, .5)


def test_rejects_halt_stale_and_oversized_children():
    size = torch.tensor([1., 1., 3., 1., 1., 1., float("nan")])
    age = torch.tensor([0., 0., 0., 6., -1., float("nan"), 0.])
    requested = torch.ones(7, dtype=torch.bool)
    halted = torch.tensor([False, True, False, False, False, False, False])
    masks = child_decision(size, requested, torch.full_like(size, 2.), torch.full_like(size, 10.),
                           age, halted, ReplayLimits(.2, 5.))
    assert [masks[k].sum().item() for k in ("halt", "stale", "size", "accepted")] == [1, 3, 2, 1]
    assert torch.stack(list(masks.values())).sum(0).tolist() == [1] * 7


def test_pacing_keeps_passive_orders_when_there_is_spare_capacity():
    env = SimpleNamespace(sim=SimpleNamespace(ag_inv=torch.tensor([4., 9., 10.])),
                          Q=torch.full((3,), 10.), N=10, k=6, K=3, cap=.5, exp_epoch_vol=torch.full((3,), 10.))
    z = torch.zeros(3)
    _, market, limit, _ = paced_child(("split", z, torch.ones(3), torch.ones(3)), env, .2)
    assert market.tolist() == [0., 2., 2.]
    assert limit.tolist() == [1., 0., 0.]


def test_residual_volume_rigorous_endpoints():
    v = torch.tensor([8., 8., 8.])
    assert torch.equal(residual_depth(v, torch.tensor([0., 2., 2.]),
                                      torch.tensor([0., 2., float("inf")])), torch.tensor([0., 4., 8.]))
    with pytest.raises(ValueError):
        residual_depth(v, v, torch.tensor([0., -1., 1.]))


def test_depth_walk_conserves_requested_quantity_with_large_depletion():
    sizes = torch.tensor([[3., 7., 5.], [2.3, .01, .5]])
    price = torch.tensor([[30., 29., 28.], [101., 100., 99.]])
    rem = torch.tensor([7., 0.003])
    fill, cash, executed = walk_depth(sizes, price, torch.tensor([8., 1000.]), rem)
    assert torch.equal(executed, rem)
    assert torch.equal(fill[0], torch.tensor([0., 2., 5.]))
    assert torch.allclose(cash, torch.tensor([2 * 29. + 5 * 28., .003 * 99.]))


def test_pacing_accounts_for_background_volume_cap_and_last_double_allowance():
    env = SimpleNamespace(sim=SimpleNamespace(ag_inv=torch.tensor([5.])), Q=torch.tensor([10.]), N=4, k=0,
                          K=3, cap=.5, exp_epoch_vol=torch.tensor([2.]))
    action = ("split", torch.zeros(1), torch.ones(1), torch.ones(1))
    _, market, limit, _ = paced_child(action, env, .2)
    # Future capacity is 1 + 1 + 2. This decision must immediately sell 1.
    assert market.item() == 1 and limit.item() == 0
