"""Unit tests (PDF 7.5): matching (conservation, no negative queues, price-time priority),
score-function gradient on a Poisson toy problem, statistics, parsers.
Run: .venv/bin/python -m pytest -q tests  (requires CUDA for simulator tests)."""
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from brace.sim.core import LOBSim, AssetTables, FlowModel, expm_small, type_layout  # noqa: E402
from brace.stats import tests as ST  # noqa: E402

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


def toy_tables(K=3, nmax=60):
    nT = 4 * K + 2
    lam = torch.full((1, nT, nmax + 1), 1.0)
    lam[:, 2 * K:4 * K, 0] = 0
    inv = torch.zeros(1, K, nmax + 1)
    inv[:, :, 10] = 1.0
    inv_cdf = torch.cumsum(inv, -1)
    mv = torch.zeros(1, nmax + 1); mv[:, 5] = 1.0
    sz = torch.zeros(1, 3, 20); sz[:, :, 5] = 1.0   # all sizes in bin [1.0, 1.25)
    edges = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 17.0, 25.0, 40.0, 100.0])
    return AssetTables(names=["TOY"], lam_qr=lam, inv_cdf=inv_cdf, inv_move_cdf=torch.cumsum(mv, -1),
                       size_cdf=torch.cumsum(sz, -1), theta=torch.tensor([0.5]), theta_reinit=torch.tensor([0.0]),
                       tick_bps=torch.tensor([1.0]), aes=torch.tensor([100.0]), vd_units=torch.tensor([1e5]),
                       sigma_d=torch.tensor([0.01]), event_rate=torch.tensor([14.0]), large_tick=torch.tensor([1.0]),
                       init_states=[torch.full((4, 2 * K), 10.0)], c_stab=torch.zeros(1), n_med=torch.tensor([10.0]),
                       size_edges=edges, n_max=nmax, size_max=20, K=K)


class Const(FlowModel):
    def rates(self, st, sim):
        from brace.sim.models import qr_base_rates
        return qr_base_rates(sim)


@pytest.mark.parametrize("device", DEVICES)
def test_no_negative_queues_and_conservation(device):
    tab = toy_tables().to(device)
    sim = LOBSim(tab, Const(), 64, torch.zeros(64, dtype=torch.long), device=device, use_graph=False).reset()
    sim.ag_inv[:] = 30.0
    sim.agent_market(torch.full((64,), 25.0, device=device), torch.ones(64, dtype=torch.bool, device=device))
    assert torch.allclose(sim.fill_vol, torch.full_like(sim.fill_vol, 25.0))
    assert torch.allclose(sim.ag_inv, torch.full_like(sim.ag_inv, 5.0))
    for _ in range(300):
        sim.step_event(torch.full((64,), 50.0, device=device))
    assert float(sim.q.min()) >= 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_price_time_priority(device):
    """A buy market order consumes the volume ahead of the agent before the agent fills."""
    tab = toy_tables().to(device)
    sim = LOBSim(tab, Const(), 4, torch.zeros(4, dtype=torch.long), device=device, use_graph=False).reset()
    K = tab.K
    sim.ag_inv[:] = 5.0
    sim.agent_limit(torch.full((4,), 5.0, device=device), torch.ones(4, dtype=torch.long, device=device),
                    torch.ones(4, dtype=torch.bool, device=device))
    ahead = sim.ag_ahead.clone()
    j = torch.full((4,), 4 * K + 1, device=device)
    v = ahead - 1.0                                   # not enough to reach the agent
    sim._apply(j, v, torch.ones(4, dtype=torch.bool, device=device))
    assert float(sim.fill_vol.max()) == 0.0
    sim._apply(j, torch.full((4,), 3.0, device=device), torch.ones(4, dtype=torch.bool, device=device))
    assert torch.allclose(sim.fill_vol, torch.full_like(sim.fill_vol, 2.0))


@pytest.mark.parametrize("device", DEVICES)
def test_cancel_never_touches_agent_volume(device):
    tab = toy_tables().to(device)
    sim = LOBSim(tab, Const(), 8, torch.zeros(8, dtype=torch.long), device=device, use_graph=False).reset()
    K = tab.K
    sim.agent_limit(torch.full((8,), 4.0, device=device), torch.ones(8, dtype=torch.long, device=device),
                    torch.ones(8, dtype=torch.bool, device=device))
    j = torch.full((8,), 3 * K, device=device)       # C_ask1
    for _ in range(30):
        sim._apply(j, torch.full((8,), 5.0, device=device), torch.ones(8, dtype=torch.bool, device=device))
    assert torch.all(sim.ag_vol == 4.0)
    assert torch.all(sim.q[:, K] >= sim.ag_vol - 1e-5)


def test_score_function_poisson():
    """d/dphi E[N] for N ~ Poisson(T exp(phi)) by the score estimator matches T exp(phi)."""
    rng = np.random.default_rng(0)
    phi, T = 0.3, 5.0
    lam = math.exp(phi)
    N = rng.poisson(lam * T, size=200000)
    score = N - lam * T                              # d/dphi [N log lam - lam T]
    est = np.mean((N - N.mean()) * score)
    assert abs(est - lam * T) / (lam * T) < 0.03


def test_expm_small():
    M = torch.tensor([[[-2.0, 1.0], [0.5, -1.0]]]) * 3.0
    assert torch.allclose(expm_small(M), torch.matrix_exp(M), atol=1e-5)


def test_stats():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 200), rng.normal(0.5, 1, 200)
    assert ST.welch(a, b)[1] < 0.01
    assert -1 <= ST.cliffs_delta(a, b) < 0
    auc, lo, hi = ST.auroc_delong(np.r_[np.ones(100), np.zeros(100)], np.r_[rng.normal(1, 1, 100), rng.normal(0, 1, 100)])
    assert 0.6 < auc < 0.9 and lo < auc < hi
    p = ST.holm([0.01, 0.04, 0.03])
    assert np.all(p >= np.array([0.01, 0.04, 0.03]))
    assert abs(ST.cvar(np.arange(100), 0.95) - 97.0) < 1e-9


def test_type_layout():
    nT, qidx, kind, side = type_layout(3)
    assert nT == 14 and int(kind[12]) == 2 and int(side[13]) == 1 and int(qidx[13]) == 3


def test_parser_golden():
    """Check the 2012 INTC LOBSTER sample in its own market directory."""
    import json
    root = Path(__file__).resolve().parents[1]
    given = os.environ.get("BRACE_LOBSTER_META")
    fixture = Path(given) if given else root / "markets/lob12/data/processed/meta_INTC.json"
    if not given and not fixture.is_file():
        pytest.skip("2012 INTC sample absent; set BRACE_LOBSTER_META to its processed metadata")
    j = json.loads(fixture.read_text())
    assert (j["meta"]["ticker"], j["meta"]["date"]) == ("INTC", "2012-06-21")
    assert j["meta"]["large_tick"] and j["meta"]["w"] == 1
    assert 400 < j["meta"]["aes"] < 520
    assert j["stats"]["n_events_qr"] > 400000
