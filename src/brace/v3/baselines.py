"""BRACE v3 W6 (PLAN_V3_phase2.md): CVaR-optimal and urgent schedules as experts of the behaviour prior.

MMM: the Min, Moallemi & Maglaras (2022) dynamic CVaR policy, copied unchanged from review_A13/scripts/w2_eval.py
(adaptation in BRACE_v2/review_A13/PLAN_W2_amend2.md; phi table mmm_phi.npz from review_A13/scripts/mmm_phi.py).
extended_expert_set: the v2 experts (brace.baselines.schedules.expert_set) plus AC kT = 3 and 6 with market orders and
MMM kT = 3. Used only when a v3 job patches brace.policy.prior.expert_set; v2 behaviour is unchanged otherwise.
"""
from pathlib import Path

import numpy as np
import torch

from brace.baselines.schedules import SchedulePolicy, child_to_action, expert_set


class MMM:
    name = "mmm"
    Q_LEVEL = 0.05
    EPS = 1e-5

    def __init__(self, kT):
        from scipy.stats import norm
        z = np.load(Path(__file__).parent / "mmm_phi.npz")
        self.qg, self.phig = torch.tensor(z["q"], dtype=torch.float64), torch.tensor(z["phi"], dtype=torch.float64)
        kap = float(norm.pdf(norm.ppf(1 - self.Q_LEVEL)))
        self.eta = (2 ** 0.5) * kap * (1.0 / float(kT)) ** 1.5 / self.Q_LEVEL

    def _phi(self, q):
        qd = q.double().cpu()
        idx = torch.searchsorted(self.qg, qd).clamp(1, len(self.qg) - 1)
        q0, q1 = self.qg[idx - 1], self.qg[idx]
        f0, f1 = self.phig[idx - 1], self.phig[idx]
        return (f0 + (f1 - f0) * (qd - q0) / (q1 - q0)).to(q.device).float()

    def reset(self, env):
        self.Qs = torch.full((env.B,), self.Q_LEVEL, device=env.dev)
        self.w_prev = None
        self.x_prev = None
        return None

    def act(self, env, obs):
        x = (env.sim.ag_inv / env.Q).clamp_min(0)
        w = obs[:, 3]
        if self.w_prev is not None:
            xp = self.x_prev.clamp_min(1e-6)
            ph = self._phi(self.Qs)
            g = -(4.0 / 3.0) ** (2.0 / 3.0) * self.eta ** (-1.0 / 3.0) * xp ** (-1.0 / 3.0) * ph ** 2 / self.Qs
            self.Qs = (self.Qs + g * (w - self.w_prev)).clamp(self.EPS, 1 - self.EPS)
        ph = self._phi(self.Qs)
        rate = (4.0 / 3.0) ** (1.0 / 3.0) * self.eta ** (-2.0 / 3.0) * x ** (1.0 / 3.0) * ph / self.Qs
        child = torch.minimum(rate * (1.0 / env.N), x) * env.Q
        self.w_prev, self.x_prev = w.clone(), x.clone()
        return child_to_action(env, child, torch.zeros_like(child))


def extended_expert_set():
    E = expert_set()
    E["ac3_mo"] = SchedulePolicy("ac", 0, kappaT=3.0)
    E["ac6_mo"] = SchedulePolicy("ac", 0, kappaT=6.0)
    E["mmm3"] = MMM(3.0)
    return E
