"""Synthetic meta-order impact and round-trip probes (E2; impact-band / no-arbitrage constraints).

Impact of a sell meta-order of Q = phi * V_D executed by TWAP (or POV) market orders:
    I(phi) = (p0 - p_end) / (sigma_D p0)    (dimensionless; published law I ~ Y phi^delta)
measured at the end of execution, plus the post-execution decay path.
Round trip: sell v at market, wait, buy v back at market. RT = buy cost - sell proceeds (>= 0
required: no round-trip arbitrage, Gatheral 2010).
"""
from __future__ import annotations

import numpy as np
import torch

from brace.sim.env import ExecEnv
from brace.baselines.schedules import SchedulePolicy


def impact_probe(env: ExecEnv, phis: list, kind: str = "twap", decay_epochs: int = 0, T_sec: float = 600.0):
    """Run one batch of TWAP/POV meta-orders; envs are split evenly across `phis`.
    Returns per-env impact I (dimensionless), phi per env, and optional decay path [B, d+1]."""
    B, dev = env.B, env.dev
    ph = torch.tensor(phis, device=dev, dtype=torch.float)[torch.arange(B, device=dev) % len(phis)]
    env.T = torch.full((B,), T_sec, device=dev)
    env.q_frac = ph
    env.kappa = torch.zeros(B, device=dev)
    obs = env.reset()
    pol = SchedulePolicy(kind, 0)
    pol.reset(env)
    for _ in range(env.N):
        obs, _, _, _ = env.step(pol.act(env, obs))
    tab = env.tab
    a = env.asset
    scale = tab.tick_bps[a] / (tab.sigma_d[a] * 1e4)
    I = (env.p0 - env.sim.pref) * scale
    path = [I.clone()]
    if decay_epochs:
        dt = env.T / env.N
        t = env.sim.t.clone()
        for d in range(decay_epochs):
            env.sim.run_until(t + (d + 1) * dt, cap=200000)
            path.append((env.p0 - env.sim.pref) * scale)
    return I, ph, torch.stack(path, 1)


def roundtrip_probe(env: ExecEnv, v_frac: float = 0.001, wait_sec: float = 10.0):
    """Sell v then buy v back at market after `wait_sec`; returns RT cost in coarse ticks per unit."""
    s = env.sim
    env.T = torch.full((env.B,), 60.0, device=env.dev)
    env.q_frac = torch.full((env.B,), v_frac, device=env.dev)
    env.reset()
    v = env.Q
    fv0, fc0 = s.fill_vol.clone(), s.fill_cash.clone()
    s.agent_market(v, torch.ones(env.B, dtype=torch.bool, device=env.dev))
    proceeds = s.fill_cash - fc0
    s.run_until(s.t + wait_sec, cap=200000)
    paid = s.agent_buy_market(v, torch.ones(env.B, dtype=torch.bool, device=env.dev))
    return (paid - proceeds) / v


def fit_power_law(phi: np.ndarray, I: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Fit log I = log Y + delta log phi on per-phi means (positive means only), bootstrap CI."""
    rng = np.random.default_rng(seed)
    ups = np.unique(phi)

    def fit(idx_by_phi):
        m = np.array([I[idx].mean() for idx in idx_by_phi])
        ok = m > 0
        if ok.sum() < 2:
            return np.nan, np.nan
        X = np.log(ups[ok])
        y = np.log(m[ok])
        d, c = np.polyfit(X, y, 1)
        return d, np.exp(c)

    groups = [np.where(phi == u)[0] for u in ups]
    d0, Y0 = fit(groups)
    bs = []
    for _ in range(n_boot):
        bs.append(fit([rng.choice(g, len(g)) for g in groups]))
    bs = np.array(bs)
    return {"delta": d0, "Y": Y0, "delta_ci": np.nanpercentile(bs[:, 0], [2.5, 97.5]).tolist(),
            "Y_ci": np.nanpercentile(bs[:, 1], [2.5, 97.5]).tolist(),
            "means": {float(u): float(I[g].mean()) for u, g in zip(ups, groups)}}


def band_bounds(phi: np.ndarray, band: dict):
    """Empirical impact band [I_lo, I_hi] at volume fraction phi (square-root law with published
    ranges; below the crossover phi_c the lower bound is extrapolated linearly, Bucci et al. 2019)."""
    phi = np.asarray(phi, dtype=float)
    lo = band["Y_lo"] * phi ** band["delta_hi"]
    hi = band["Y_hi"] * phi ** band["delta_lo"]
    pc = band["linear_below"]
    lin_lo = band["Y_lo"] * pc ** band["delta_hi"] * (phi / pc)
    lo = np.where(phi < pc, np.minimum(lo, lin_lo), lo)
    return lo, hi
