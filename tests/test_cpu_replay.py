"""Parity of the optional compiled replay with the registered PyTorch CPU path."""
import numpy as np
import pytest
import torch

from test_core import toy_tables
from brace.replay.replay import ReplaySim
from brace.sim.core import STATE_NAMES


def test_fast_cpu_replay_matches_states_and_rng(monkeypatch):
    pytest.importorskip("numba")
    rng = np.random.default_rng(3917)
    lengths = [0, 333, 21, 289, 11]
    B, K = len(lengths), 3
    n = sum(lengths)
    ends = np.cumsum(lengths)
    q = rng.uniform(0, 9, (n, 2 * K)).astype("float32")
    q[rng.random(q.shape) < .35] = 0
    win = {"t": np.concatenate([np.arange(l) for l in lengths]).astype("float32"),
           "j": rng.integers(-1, 4 * K + 2, n), "v": rng.uniform(0, 7, n).astype("float32"),
           "p": rng.integers(-3, 4, n).astype("float32"), "q": q, "q0": q[:B].copy(),
           "start": np.r_[0, ends[:-1]], "end": ends}

    def run(fast):
        monkeypatch.setenv("BRACE_FAST_CPU_REPLAY", str(int(fast)))
        sim = ReplaySim(toy_tables(), B, torch.zeros(B, dtype=torch.long), win, device="cpu", seed=97)
        sim.reset()
        sim.ag_inv.fill_(100)
        records = []
        for target in (0., 19., 327., 400.):
            sim.agent_cancel()
            sim.agent_limit(torch.tensor([0.5, 4., 6., 1., 3.]), torch.tensor([1, 1, 2, 3, 2]), torch.ones(B, dtype=torch.bool))
            steps = sim.run_until(torch.full((B,), target))
            records.append(({name: getattr(sim, name).clone() for name in STATE_NAMES},
                            sim.mst["ptr"].clone(), steps, torch.get_rng_state()))
        return records

    for eager, compiled in zip(run(False), run(True)):
        for name in STATE_NAMES:
            torch.testing.assert_close(eager[0][name], compiled[0][name], atol=0, rtol=0, msg=name)
        assert torch.equal(eager[1], compiled[1])
        assert eager[2] == compiled[2]
        assert torch.equal(eager[3], compiled[3])
