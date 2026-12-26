"""W2: triggered BRACE variants (development tuning first; see PLAN_W2.md). run_eval.py with extra policy names:

  trig:<rid>:<theta>      TWAP (the study's run:twap@qrr_s0) until the price has moved against the order by >= theta
                          half-spreads since arrival; from then on (latched, per order) the study policy run:<rid>.
  trigac:<kT>:<theta>     classical control: the same trigger, then an Almgren-Chriss schedule of urgency kT over the
                          remaining horizon on the inventory held at the trigger.
  (PLAN_W2_amend1.md)
  trigaim:<rid>:<theta>   as trig, but the trigger is a move *in favour* of the order (aggressive in the money)
  trigacaim:<kT>:<theta>  classical AIM: favourable trigger, then AC(kT) on the remaining horizon
  imbg:<rid>:<tau>        per decision: run:<rid>'s action if imb < -tau (pressure against a seller), else TWAP's
  imbtw:<tau>             classical: TWAP child x 1.5 if imb < -tau, x 0.5 if imb > tau, else x 1 (market orders)
  lim:<rid>:<umax>        run:<rid>'s action with its child size capped at umax TWAP slices (same placement)
  env W2_KAPPA=<value>    evaluate every policy at this CVaR-budget input instead of k_ref (kappa-relaxed BRACE)
  (PLAN_W2_amend2.md)
  mmm:<kT>                Min-Moallemi-Maglaras (2022) CVaR-optimal dynamic policy, q = 0.05, time scale tau* = T/kT
  mmmexp:<kT>             its static CVaR-optimal counterpart: exponential holdings exp(-k kT / N), continuous MOs

  python w2_eval.py EXP SET POLICIES [run_eval flags]       (same arguments and outputs as run_eval.py)

The learned policy is called at every decision (so any internal state follows the episode), but its action is used
only once the order is triggered. Both TWAP and the study policies act on the same 21-action table, so the mixed
action is a per-order choice between two valid action indices. Seller convention: adverse = reference price below
the arrival price (buy cells are price-mirrored sells, so the same rule applies).
"""
import os
import sys

import torch

import harness as H
import run_eval

_orig_policy_from = H.policy_from


class Trigger:
    name = "trigger"

    def __init__(self, fast, theta_hs, classical_kT=None, favourable=False):
        self.base = _orig_policy_from("run:twap@qrr_s0")
        self.fast, self.theta, self.kT, self.fav = fast, float(theta_hs), classical_kT, favourable

    def reset(self, env):
        r = self.base.reset(env)
        if self.fast is not None:
            self.fast.reset(env)
        self.p_arr = None
        self.trig = torch.zeros(env.B, dtype=torch.bool, device=env.dev)
        self.k_trig = torch.zeros(env.B, dtype=torch.long, device=env.dev)
        self.inv_trig = torch.zeros(env.B, device=env.dev)
        self.n_trig_at = []
        return r

    def _classical(self, env):
        from brace.baselines.schedules import child_to_action
        N, k = env.N, env.k
        rem = (N - self.k_trig).clamp_min(1).float()
        s_next = ((k + 1 - self.k_trig).float() / rem).clamp(0, 1)
        kT = torch.full_like(s_next, float(self.kT)).clamp_min(1e-4)
        x_next = torch.sinh(kT * (1 - s_next)) / torch.sinh(kT)
        inv = env.sim.ag_inv.clamp_min(0)
        child = (inv - self.inv_trig * x_next).clamp_min(0)
        return child_to_action(env, child, torch.zeros_like(child))

    def act(self, env, obs):
        if self.p_arr is None or env.k == 0:                     # arrival price (after the warm-up)
            self.p_arr = env.sim.pref.clone()
        adverse_hs = (self.p_arr - env.sim.pref) / 0.5          # coarse ticks -> half-spreads; > 0: price fell
        move = -adverse_hs if self.fav else adverse_hs
        new = (~self.trig) & (move >= self.theta) & (env.k < env.N - 1)
        self.k_trig = torch.where(new, torch.full_like(self.k_trig, env.k), self.k_trig)
        self.inv_trig = torch.where(new, env.sim.ag_inv.clamp_min(0), self.inv_trig)
        self.trig = self.trig | new
        a_base = self.base.act(env, obs)
        assert not isinstance(a_base, tuple), "TWAP must act on the action table"
        if self.fast is not None:
            a_fast = self.fast.act(env, obs)
            assert not isinstance(a_fast, tuple)
        else:
            a_fast = self._classical(env)
        a_base, a_fast = a_base.to(env.dev).long(), a_fast.to(env.dev).long()
        return torch.where(self.trig, a_fast, a_base)


U_GRID = None


def _u_index(env):
    global U_GRID
    if U_GRID is None:
        U_GRID = torch.tensor(env.cfg["execution"]["u_grid"], device=env.dev)
    return U_GRID


class ImbGate:
    """Per decision: the learned policy's action when the top-of-book imbalance signals pressure against the order
    (imb < -tau for a seller), else TWAP's. No latch."""
    name = "imbgate"

    def __init__(self, fast, tau):
        self.base, self.fast, self.tau = _orig_policy_from("run:twap@qrr_s0"), fast, float(tau)

    def reset(self, env):
        r = self.base.reset(env)
        self.fast.reset(env)
        return r

    def act(self, env, obs):
        a_base = self.base.act(env, obs).to(env.dev).long()
        a_fast = self.fast.act(env, obs).to(env.dev).long()
        return torch.where(obs[:, 2] < -self.tau, a_fast, a_base)


class ImbTilt:
    """Classical imbalance-tilted TWAP (market orders)."""
    name = "imbtilt"

    def __init__(self, tau):
        self.tau = float(tau)

    def reset(self, env):
        return None

    def act(self, env, obs):
        from brace.baselines.schedules import child_to_action
        inv = env.sim.ag_inv.clamp_min(0)
        tw = inv / (env.N - env.k)
        tilt = torch.where(obs[:, 2] < -self.tau, torch.full_like(tw, 1.5),
                           torch.where(obs[:, 2] > self.tau, torch.full_like(tw, 0.5), torch.ones_like(tw)))
        child = torch.minimum(tw * tilt, inv)
        return child_to_action(env, child, torch.zeros_like(child))


class SpeedLimit:
    """The learned policy's action with its child size capped at umax TWAP slices (placement kept)."""
    name = "speedlimit"

    def __init__(self, fast, umax):
        self.fast, self.umax = fast, float(umax)

    def reset(self, env):
        return self.fast.reset(env)

    def act(self, env, obs):
        a = self.fast.act(env, obs).to(env.dev).long()
        ug = _u_index(env)
        u = env.u_tab[a]
        plc = env.p_tab[a]
        cap_iu = int((ug <= self.umax + 1e-9).nonzero().max())
        capped = 1 + (cap_iu - 1) * 4 + plc.clamp(0, 3)
        return torch.where((u > self.umax + 1e-9) & (a != 0), capped, a)


class MMM:
    """Min, Moallemi & Maglaras (2022) dynamic CVaR policy, adapted as in PLAN_W2_amend2.md (units: horizon T,
    horizon volatility, fraction of the order; sigma = 1; q = 0.05; eta from tau* = T/kT)."""
    name = "mmm"
    Q_LEVEL = 0.05
    EPS = 1e-5

    def __init__(self, kT):
        import numpy as np
        from pathlib import Path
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
        from brace.baselines.schedules import child_to_action
        x = (env.sim.ag_inv / env.Q).clamp_min(0)
        w = obs[:, 3]
        if self.w_prev is not None:                               # quantile update with the last interval's move
            xp = self.x_prev.clamp_min(1e-6)
            ph = self._phi(self.Qs)
            g = -(4.0 / 3.0) ** (2.0 / 3.0) * self.eta ** (-1.0 / 3.0) * xp ** (-1.0 / 3.0) * ph ** 2 / self.Qs
            self.Qs = (self.Qs + g * (w - self.w_prev)).clamp(self.EPS, 1 - self.EPS)
        ph = self._phi(self.Qs)
        rate = (4.0 / 3.0) ** (1.0 / 3.0) * self.eta ** (-2.0 / 3.0) * x ** (1.0 / 3.0) * ph / self.Qs
        child = torch.minimum(rate * (1.0 / env.N), x) * env.Q
        self.w_prev, self.x_prev = w.clone(), x.clone()
        return child_to_action(env, child, torch.zeros_like(child))


def mmm_exp(kT):
    def h(env):
        j = torch.arange(env.N + 1, device=env.dev).float()
        x = torch.exp(-j * float(kT) / env.N)
        x[-1] = 0.0
        return x.expand(env.B, -1).clone()
    return H.TrajectoryPolicy(h)


def policy_from(name, out_dir=None):
    kind, arg = name.split(":", 1)
    if kind == "trig":
        rid, theta = arg.rsplit(":", 1)
        return Trigger(_orig_policy_from(f"run:{rid}"), float(theta))
    if kind == "trigac":
        kT, theta = arg.split(":")
        return Trigger(None, float(theta), classical_kT=float(kT))
    if kind == "trigaim":
        rid, theta = arg.rsplit(":", 1)
        return Trigger(_orig_policy_from(f"run:{rid}"), float(theta), favourable=True)
    if kind == "trigacaim":
        kT, theta = arg.split(":")
        return Trigger(None, float(theta), classical_kT=float(kT), favourable=True)
    if kind == "imbg":
        rid, tau = arg.rsplit(":", 1)
        return ImbGate(_orig_policy_from(f"run:{rid}"), float(tau))
    if kind == "imbtw":
        return ImbTilt(float(arg))
    if kind == "mmm":
        return MMM(float(arg))
    if kind == "mmmexp":
        return mmm_exp(float(arg))
    if kind == "lim":
        rid, umax = arg.rsplit(":", 1)
        return SpeedLimit(_orig_policy_from(f"run:{rid}"), float(umax))
    return _orig_policy_from(name, out_dir)


H.policy_from = policy_from
if os.environ.get("W2_KAPPA"):                                   # kappa-relaxed evaluation (PLAN_W2_amend1.md)
    _kr = H.kappa_range

    def _kappa_range_override():
        d = dict(_kr())
        d["k_ref"] = float(os.environ["W2_KAPPA"])
        return d
    H.kappa_range = _kappa_range_override
run_eval.H = H

if __name__ == "__main__":
    sys.exit(run_eval.main())
