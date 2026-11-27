"""Learned baselines: A11 CMA-ES parametric schedule, Double-DQN (Espana et al. 2025),
logistic-normal actor-critic (Cheridito & Weiss 2025), MOPO-style uncertainty penalty (A5)."""
from __future__ import annotations

import math
import time

import cma
import numpy as np
import torch
import torch.nn as nn

from brace.baselines.schedules import ParametricPolicy, clip_params, child_to_action
from brace.policy.cvar import cvar
from brace.policy.networks import QNet
from brace.utils.common import get_logger

log = get_logger("baselines")


# ============================================================================= A11 CMA-ES
def run_policy_batch(env, policy, sampler=None, kappa=None):
    if sampler is not None:
        T, q, k = sampler.sample(env.B, env.dev)
        env.T, env.q_frac, env.kappa = T, q, (k if kappa is None else torch.full_like(k, kappa))
    obs = env.reset()
    policy.reset(env)
    for _ in range(env.N):
        obs, _, _, _ = env.step(policy.act(env, obs))
    return env.cost_hs


def train_cmaes(env, sampler, alpha, kappa: float | None, popsize=12, gens=25, sigma0=0.5, seed=0,
                risk_weight=1.0, history=None):
    """Minimise E[C] + mu * max(0, CVaR_alpha(C) - kappa) (or E[C] + risk_weight * CVaR if kappa is None).
    The whole population is evaluated in one simulator batch with common random numbers."""
    B = env.B
    per = B // popsize
    es = cma.CMAEvolutionStrategy(ParametricPolicy.x0.tolist(), sigma0,
                                  {"popsize": popsize, "seed": seed + 1, "verbose": -9,
                                   "bounds": [ParametricPolicy.lo.tolist(), ParametricPolicy.hi.tolist()]})
    best = (1e18, ParametricPolicy.x0.copy())
    for g in range(gens):
        X = np.array(es.ask())
        th = torch.as_tensor(np.repeat(clip_params(X), per, 0), dtype=torch.float, device=env.dev)
        th = torch.cat([th, th[: B - th.shape[0]]]) if th.shape[0] < B else th
        # common random numbers: identical episode draws for every candidate
        torch.manual_seed(seed * 1000 + g)
        T, q, k = sampler.sample(per, env.dev)
        env.T, env.q_frac = T.repeat(popsize)[:B], q.repeat(popsize)[:B]
        env.kappa = torch.full((B,), float(kappa if kappa is not None else 0.0), device=env.dev)
        obs = env.reset()
        pol = ParametricPolicy(th)
        pol.reset(env)
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        C = env.cost_hs.cpu().numpy()
        f = []
        for i in range(popsize):
            c = C[i * per:(i + 1) * per]
            cv = cvar(c, alpha)
            f.append(c.mean() + (10.0 * max(0.0, cv - kappa) if kappa is not None else risk_weight * cv))
        es.tell(X.tolist(), f)
        i = int(np.argmin(f))
        if f[i] < best[0]:
            best = (f[i], clip_params(X[i]))
        if history is not None:
            history.append({"gen": g, "best_f": float(min(f)), "mean_f": float(np.mean(f))})
    return best[1], best[0]


# ============================================================================= DDQN
def dqn_features(env, obs):
    """(time, inventory, price, depth) features as in Espana et al. (+ imbalance)."""
    return torch.stack([obs[:, 0], obs[:, 1], obs[:, 3], obs[:, 18], obs[:, 21], obs[:, 2], obs[:, 10]], -1)


class DQNPolicy:
    def __init__(self, q: QNet, actions: torch.Tensor, eps=0.0):
        self.q, self.actions, self.eps = q, actions, eps

    def reset(self, env):
        pass

    def act(self, env, obs):
        with torch.no_grad():
            qv = self.q(dqn_features(env, obs))
        a = qv.argmax(-1)
        if self.eps > 0:
            r = torch.rand(env.B, device=env.dev) < self.eps
            a = torch.where(r, torch.randint(0, len(self.actions), (env.B,), device=env.dev), a)
        return self.actions.to(env.dev)[a]

    def state_dict(self):
        return {"q": self.q.state_dict(), "actions": self.actions.cpu()}


def train_ddqn(env, sampler, iterations=25, placement=True, seed=0, lr=1e-3, gamma=1.0, history=None):
    torch.manual_seed(seed)
    n_full = env.n_actions
    actions = torch.arange(n_full) if placement else torch.tensor([0] + [1 + 4 * i for i in range(5)])
    q = QNet(7, len(actions)).to(env.dev)
    tgt = QNet(7, len(actions)).to(env.dev)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buf = []
    for it in range(iterations):
        eps = max(0.05, 1.0 - it / (0.6 * iterations))
        pol = DQNPolicy(q, actions, eps)
        T, qq, k = sampler.sample(env.B, env.dev)
        env.T, env.q_frac, env.kappa = T, qq, k
        obs = env.reset()
        tr = []
        for step in range(env.N):
            f = dqn_features(env, obs)
            with torch.no_grad():
                qa = q(f).argmax(-1)
            r_ = torch.rand(env.B, device=env.dev) < eps
            ai = torch.where(r_, torch.randint(0, len(actions), (env.B,), device=env.dev), qa)
            obs, cost, done, _ = env.step(actions.to(env.dev)[ai])
            tr.append((f, ai, -cost, dqn_features(env, obs), torch.full((env.B,), float(done), device=env.dev)))
        buf.append([torch.cat(x) for x in zip(*tr)])
        buf = buf[-8:]
        data = [torch.cat(x) for x in zip(*buf)]
        n = data[0].shape[0]
        for _ in range(200):
            idx = torch.randint(0, n, (512,), device=env.dev)
            s, a, r, s2, d = (x[idx] for x in data)
            with torch.no_grad():
                a2 = q(s2).argmax(-1)
                y = r + gamma * (1 - d) * tgt(s2).gather(1, a2.unsqueeze(1)).squeeze(1)
            pred = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tgt.load_state_dict(q.state_dict())
        if history is not None:
            history.append({"it": it, "mean_hs": float(env.cost_hs.mean()), "eps": eps})
    return DQNPolicy(q, actions, 0.0)


# ============================================================================= logistic-normal AC
class LNActor(nn.Module):
    """Gaussian over [log-participation, 4 allocation logits]; allocations = softmax over
    {MO, L1, L2, L3} (logistic-normal), executed as one market order plus one limit order at the
    dominant limit level."""
    def __init__(self, d_obs, hidden=64):
        super().__init__()
        self.gru = nn.GRU(d_obs, hidden, batch_first=True)
        self.mu = nn.Linear(hidden, 5)
        self.log_std = nn.Parameter(torch.full((5,), -0.5))
        self.v = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, obs_seq):
        y, _ = self.gru(obs_seq)
        return self.mu(y), self.log_std.exp().expand_as(self.mu(y)), self.v(y).squeeze(-1)


def ln_execute(env, z):
    u = torch.exp(z[:, 0]).clamp(0, 3.0)
    w = torch.softmax(z[:, 1:], -1)
    s = env.sim
    child = torch.minimum(u * env.Q / env.N, s.ag_inv.clamp_min(0))
    lvl = w[:, 1:].argmax(-1) + 1
    return child * w[:, 0], child * (1 - w[:, 0]), lvl


class LNPolicy:
    def __init__(self, actor, greedy=True):
        self.actor, self.greedy = actor, greedy

    def reset(self, env):
        self.obs = []

    def act(self, env, obs):
        self.obs.append(obs)
        with torch.no_grad():
            mu, std, _ = self.actor(torch.stack(self.obs, 1))
        z = mu[:, -1] if self.greedy else mu[:, -1] + std[:, -1] * torch.randn_like(mu[:, -1])
        return ("split",) + ln_execute(env, z)


def train_lnac(env, sampler, iterations=25, seed=0, lr=3e-4, history=None):
    torch.manual_seed(seed)
    actor = LNActor(env.OBS_DIM).to(env.dev)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    for it in range(iterations):
        T, q, k = sampler.sample(env.B, env.dev)
        env.T, env.q_frac, env.kappa = T, q, k
        obs = env.reset()
        O, Z, LP, R, V = [], [], [], [], []
        for step in range(env.N):
            O.append(obs)
            with torch.no_grad():
                mu, std, v = actor(torch.stack(O, 1))
            d = torch.distributions.Normal(mu[:, -1], std[:, -1])
            z = d.sample()
            LP.append(d.log_prob(z).sum(-1)); Z.append(z); V.append(v[:, -1])
            obs, cost, _, _ = env.step(("split",) + ln_execute(env, z))
            R.append(-cost)
        Ot, Zt, LPt, Rt, Vt = torch.stack(O, 1), torch.stack(Z, 1), torch.stack(LP, 1), torch.stack(R, 1), torch.stack(V, 1)
        ret = torch.flip(torch.cumsum(torch.flip(Rt, [1]), 1), [1])
        adv = ret - Vt
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(4):
            mu, std, v = actor(Ot)
            lp = torch.distributions.Normal(mu, std).log_prob(Zt).sum(-1)
            ratio = torch.exp(lp - LPt)
            pg = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            loss = pg + 0.5 * nn.functional.smooth_l1_loss(v, ret)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt.step()
        if history is not None:
            history.append({"it": it, "mean_hs": float(env.cost_hs.mean())})
    return LNPolicy(actor)


# ============================================================================= MOPO penalty
class MOPOPenalty:
    """u(s) = std across an ensemble of residual heads of the predicted log-intensities at the
    current book state (shared GRU state of the nominal model); penalty lambda_u * u per decision."""
    def __init__(self, heads: list, lam_u: float = 1.0):
        self.heads, self.lam_u = heads, lam_u

    def __call__(self, env):
        s = env.sim
        st = s.mst
        g = torch.stack([h.g(st["h"], s.q, s.asset) for h in self.heads], 0)        # [M, B, nT]
        with torch.no_grad():
            return self.lam_u * g.std(0).mean(-1)
