"""Classical execution policies (A1, A9, experts of the behaviour prior) and the A11 parametric
adaptive schedule. Every policy implements reset(env) and act(env, obs) -> action [B]
(or a split order for the logistic-normal baseline)."""
from __future__ import annotations

import math

import numpy as np
import torch


def child_to_action(env, child: torch.Tensor, placement: torch.Tensor) -> torch.Tensor:
    """Map a desired child size (AES units) and placement (0 MO, 1..3 limit level) to the
    nearest action of the discrete grid (u multiples of the TWAP slice)."""
    u_grid = torch.tensor(env.cfg["execution"]["u_grid"], device=env.dev)
    u = child / (env.Q / env.N)
    iu = (u.unsqueeze(-1) - u_grid).abs().argmin(-1)
    a = 1 + (iu - 1).clamp_min(0) * 4 + placement.long().clamp(0, 3)
    return torch.where(iu == 0, torch.zeros_like(a), a)


def ac_trajectory(N: int, kappaT: torch.Tensor) -> torch.Tensor:
    """Almgren-Chriss holdings x_k / Q at k = 0..N:  sinh(kappa (T - t_k)) / sinh(kappa T)."""
    t = torch.arange(N + 1, device=kappaT.device).float() / N
    kT = kappaT.clamp_min(1e-4).unsqueeze(-1)
    return torch.sinh(kT * (1 - t)) / torch.sinh(kT)


class SchedulePolicy:
    """Deterministic schedule on the remaining inventory with a fixed placement rule."""
    name = "schedule"

    def __init__(self, kind="twap", placement=0, kappaT=0.0, rho=None, profile=None, behind_mo=None,
                 imb_threshold=None, v2_combined=False, v2_own_schedule=False):
        self.kind, self.placement, self.kappaT, self.rho = kind, placement, kappaT, rho
        self.profile, self.behind_mo, self.imb_threshold = profile, behind_mo, imb_threshold
        # v2 placement rules (docs/DESIGN.md 2.3): v2_own_schedule = catch-up measured against the policy's own
        # trajectory (the original rule used the TWAP line for every schedule); v2_combined = imbalance AND schedule
        self.v2_combined, self.v2_own_schedule = v2_combined, v2_own_schedule

    def reset(self, env):
        B, N = env.B, env.N
        kT = torch.full((B,), float(self.kappaT), device=env.dev) if not isinstance(self.kappaT, torch.Tensor) \
            else self.kappaT.to(env.dev)
        if self.kind == "ac":
            self.x = ac_trajectory(N, kT)                                   # [B, N+1]
        elif self.kind == "ow":
            # Obizhaeva-Wang: block Q/(rho T + 2) at both ends, uniform in between
            rT = (self.rho * env.T).clamp_min(1e-3)
            blk = 1.0 / (rT + 2.0)
            cont = rT / (rT + 2.0)
            k = torch.arange(N + 1, device=env.dev).float()
            x = 1.0 - blk.unsqueeze(-1) - cont.unsqueeze(-1) * k / N
            x[:, 0] = 1.0
            x[:, -1] = 0.0
            self.x = x.clamp(0, 1)
        elif self.kind == "vwap":
            w = self.profile if self.profile is not None else torch.ones(B, N, device=env.dev)
            cw = torch.cumsum(w, -1) / w.sum(-1, keepdim=True)
            self.x = torch.cat([torch.ones(B, 1, device=env.dev), 1 - cw], -1)
        else:
            self.x = 1.0 - torch.arange(N + 1, device=env.dev).float().expand(B, -1) / N

    def target_child(self, env):
        k = env.k
        inv = env.sim.ag_inv.clamp_min(0)
        if self.kind == "pov":
            rate = env.Q / (env.N * env.exp_epoch_vol.clamp_min(1e-3))
            vol = env.last["vol"] if k > 0 else env.exp_epoch_vol
            return torch.minimum(rate * vol, inv)
        if self.kind == "twap":
            return inv / (env.N - k)
        target_after = self.x[:, k + 1] * env.Q
        return (inv - target_after).clamp_min(0)

    def act(self, env, obs):
        child = self.target_child(env)
        plc = torch.full((env.B,), int(self.placement), device=env.dev)
        if self.behind_mo is not None and self.imb_threshold is not None and self.v2_combined:
            # v2 (ac_lo_imb): passive at the best quote only while the queue imbalance favours a seller
            # (Cartea, Donnelly & Jaimungal 2018; Lehalle & Mounjid 2017) AND the order is on schedule
            # (Cartea & Jaimungal 2015); otherwise a market order. 'Behind' is measured against the policy's
            # own trajectory.
            behind = (env.sim.ag_inv - self._sched(env)) / env.Q
            ok = (obs[:, 2] > self.imb_threshold) & (behind <= self.behind_mo)
            plc = torch.where(ok, torch.ones_like(plc), torch.zeros_like(plc))
            return child_to_action(env, child, plc)
        if self.behind_mo is not None:       # Cartea-Jaimungal style: passive unless behind schedule
            sched = self._sched(env) if self.v2_own_schedule else (1.0 - (env.k) / env.N) * env.Q
            behind = (env.sim.ag_inv - sched) / env.Q
            plc = torch.where(behind > self.behind_mo, torch.zeros_like(plc), torch.ones_like(plc))
        if self.imb_threshold is not None:   # imbalance placement heuristic
            imb = obs[:, 2]
            plc = torch.where(imb > self.imb_threshold, torch.ones_like(plc), torch.zeros_like(plc))
        return child_to_action(env, child, plc)

    def _sched(self, env):
        """Holdings the policy's own schedule prescribes at the current decision (v2)."""
        if hasattr(self, "x"):
            return self.x[:, env.k] * env.Q
        return (1.0 - env.k / env.N) * env.Q


def expert_set():
    """Experts of the behaviour prior (TWAP, VWAP, POV, AC at several risk aversions, placement)."""
    E = {"twap_mo": SchedulePolicy("twap", 0), "twap_l1": SchedulePolicy("twap", 1),
         "pov_mo": SchedulePolicy("pov", 0), "vwap_mo": SchedulePolicy("vwap", 0)}
    for kT in (1.0, 2.0, 4.0):
        E[f"ac{int(kT)}_mo"] = SchedulePolicy("ac", 0, kappaT=kT)
    E["cj_place"] = SchedulePolicy("twap", 1, behind_mo=0.05)
    E["imb_place"] = SchedulePolicy("twap", 0, imb_threshold=0.2)
    E["ac2_l1"] = SchedulePolicy("ac", 1, kappaT=2.0)
    return E


# ------------------------------------------------------------------------------ A11
class ParametricPolicy:
    """A11: u_k = u_AC(t; kappaT) * exp(w . phi(x_t)) with threshold placement rules.

    theta (per env) = [kappaT, w_imb, w_price, w_vol, w_behind, w_fill, tau_imb, tau_behind, tau_deep, log_scale]
    """
    n_params = 10
    lo = np.array([0.0, -2, -2, -2, -2, -2, -1.0, -0.5, 0.0, -1.0])
    hi = np.array([6.0, 2, 2, 2, 2, 2, 1.0, 0.5, 1.5, 1.0])
    x0 = np.array([1.0, 0, 0, 0, 0, 0, 1.0, 0.5, 1.5, 0.0])

    def __init__(self, theta: torch.Tensor):
        self.theta = theta           # [B, 10] (one row per env; CMA-ES population tiles it)

    def reset(self, env):
        th = self.theta.to(env.dev)
        if th.dim() == 1:
            th = th.expand(env.B, -1)
        self.th = th
        self.x = ac_trajectory(env.N, th[:, 0])

    def act(self, env, obs):
        th, k = self.th, env.k
        sched_after = self.x[:, k + 1] * env.Q
        inv = env.sim.ag_inv.clamp_min(0)
        base = (inv - sched_after).clamp_min(0)
        behind = (inv - self.x[:, k] * env.Q) / env.Q
        phi = torch.stack([obs[:, 2], obs[:, 3], obs[:, 5] - 1.0, behind * 5, obs[:, 7] - 0.5], -1)
        mult = torch.exp((th[:, 1:6] * phi).sum(-1) + th[:, 9])
        child = torch.minimum(base * mult, inv)
        imb = obs[:, 2]
        plc = torch.zeros(env.B, dtype=torch.long, device=env.dev)
        plc = torch.where((imb > th[:, 6]) & (behind < th[:, 7]), torch.ones_like(plc), plc)
        plc = torch.where((imb > th[:, 8]) & (behind < th[:, 7]), torch.full_like(plc, 2), plc)
        return child_to_action(env, child, plc)


def clip_params(x):
    return np.clip(x, ParametricPolicy.lo, ParametricPolicy.hi)
