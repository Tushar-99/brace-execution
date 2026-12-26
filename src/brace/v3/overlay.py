"""BRACE v4 (PLAN_V4_overlay.md): bases for BRACE's SNES correction placed on top of a classical schedule.

MMMBase: the Min, Moallemi & Maglaras (2022) CVaR-optimal dynamic schedule (brace.v3.baselines.MMM, unchanged) as the
base of brace.policy.es.ESResidualPolicy, in the same form as brace.policy.es.ACBase: preference 1.0 for the base's
action and 0 for every other action, so theta = 0 is MMM itself. Features (4): remaining inventory / Q, elapsed
steps / N, MMM's child order in TWAP slices (the action's u), MMM's running quantile.
"""
import torch

from brace.v3.baselines import MMM


class MMMBase:
    def __init__(self, kT):
        self.kT = float(kT)
        self.s = MMM(self.kT)
        self.hidden = 4

    def reset(self, env):
        self.s.reset(env)

    @torch.no_grad()
    def step(self, env, obs):
        inv = env.sim.ag_inv.clamp_min(0) / env.Q
        a = self.s.act(env, obs).to(env.dev).long()          # one call per decision: updates MMM's quantile
        l0 = torch.zeros(env.B, env.n_actions, device=env.dev)
        l0.scatter_(1, a.unsqueeze(1), 1.0)
        g = torch.stack([inv, torch.full_like(inv, env.k / env.N), env.u_tab[a].float(), self.s.Qs.float()], -1)
        return l0, g
