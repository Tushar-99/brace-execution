"""Behaviour prior l0 (PDF 5A step 5): roll out TWAP, VWAP, POV, Almgren-Chriss at several risk
aversions and placement heuristics in nominal QR-R; weight by advantage (AWR, Peng et al. 2019);
mix with a uniform floor. With common random numbers every expert faces identical episodes, so
the episode-level advantage of expert e is A_e = -(C_e - mean_e' C_e')."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from brace.baselines.schedules import expert_set
from brace.policy.cvar import cvar
from brace.policy.networks import PriorNet
from brace.utils.common import get_logger

log = get_logger("prior")


def rollout_record(env, policy, T, q, k, rewind_seed: int):
    env.sim._n_resets = rewind_seed - 1
    env.T, env.q_frac, env.kappa = T, q, k
    obs = env.reset()
    policy.reset(env)
    O, A = [], []
    for _ in range(env.N):
        a = policy.act(env, obs)
        O.append(obs)
        A.append(a)
        obs, _, _, _ = env.step(a)
    return torch.stack(O, 1), torch.stack(A, 1), env.cost_hs.clone()


def fit_prior(env, sampler, n_batches=4, epochs=40, temperature=1.0, alpha=0.95, seed=0, dev="cuda"):
    torch.manual_seed(seed)
    experts = expert_set()
    obs_all, act_all, w_all = [], [], []
    stats = {n: [] for n in experts}
    for bi in range(n_batches):
        T, q, k = sampler.sample(env.B, env.dev)
        res = {}
        for name, pol in experts.items():
            res[name] = rollout_record(env, pol, T, q, k, rewind_seed=1000 + bi)
            stats[name].append(res[name][2].cpu().numpy())
        C = torch.stack([r[2] for r in res.values()])                 # [E, B]
        A = -(C - C.mean(0, keepdim=True))
        beta = temperature * C.std().clamp_min(1e-3)
        W = torch.softmax(A / beta, 0) * len(experts)                # per-episode weights across experts
        for e, (name, r) in enumerate(res.items()):
            obs_all.append(r[0]); act_all.append(r[1]); w_all.append(W[e])
    O = torch.cat(obs_all)
    Aa = torch.cat(act_all)
    Wt = torch.cat(w_all)
    net = PriorNet(O.shape[-1], env.n_actions).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    n = O.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, 2048):
            idx = perm[i:i + 2048]
            logits, _ = net(O[idx])
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Aa[idx].reshape(-1), reduction="none")
            loss = (ce.view(len(idx), -1).mean(1) * Wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 9:
            log.info(f"prior epoch {ep} weighted CE {tot / n:.4f}")
    summary = {name: {"mean_hs": float(np.concatenate(v).mean()), "cvar_hs": cvar(np.concatenate(v), alpha)}
               for name, v in stats.items()}
    return net, summary
