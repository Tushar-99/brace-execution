"""Pre-trade controls for the synchronous sell-side historical execution harness."""
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReplayLimits:
    max_child_fraction: float
    max_age_seconds: float

    def __post_init__(self):
        if not 0 < self.max_child_fraction <= 1 or not (
                math.isfinite(self.max_age_seconds) and self.max_age_seconds >= 0):
            raise ValueError("Invalid child fraction or maximum feed age")


def child_decision(size, requested, available, parent, age, halted, limits):
    """Reasons are mutually exclusive. Requests with invalid inputs fail closed."""
    valid = (torch.isfinite(size) & (size > 0) & torch.isfinite(available) & torch.isfinite(parent)
             & (parent > 0) & (size <= available) & (size <= limits.max_child_fraction * parent))
    fresh = torch.isfinite(age) & (age >= 0) & (age <= limits.max_age_seconds)
    return {"halt": requested & halted,
            "stale": requested & ~halted & ~fresh,
            "size": requested & ~halted & fresh & ~valid,
            "accepted": requested & ~halted & fresh & valid}


def residual_depth(volume, elapsed, life):
    """Per-stock exponential refill. Zero is immediate even at the same timestamp."""
    if torch.isnan(life).any() or (life < 0).any():
        raise ValueError("Invalid half-life")
    nonzero = life > 0
    safe_life = torch.where(nonzero, life, torch.ones_like(life))
    return torch.where(nonzero, volume * torch.exp2(-elapsed.clamp_min(0) / safe_life), 0.0)


def paced_child(action, env, max_fraction):
    """Keep sell requests inside the per-order cap and reserve enough future capacity."""
    if not math.isfinite(max_fraction) or not 0 < max_fraction <= 1:
        raise ValueError("Invalid child-order fraction")
    inv = env.sim.ag_inv.clamp_min(0)
    child_cap = env.Q * max_fraction
    volume_cap = env.cap * env.exp_epoch_vol
    ordinary_cap = torch.minimum(child_cap, volume_cap)
    last_cap = torch.minimum(child_cap, 2 * volume_cap)
    after = env.N - env.k - 1
    cap = torch.minimum(ordinary_cap if after else last_cap, inv)
    if isinstance(action, tuple):
        _, wanted_market, wanted_limit, level = action
    else:
        level = env.p_tab[action]
        wanted = env.u_tab[action] * env.Q / env.N
        wanted_market = torch.where(level == 0, wanted, 0.0)
        wanted_limit = torch.where(level > 0, wanted, 0.0)
    future_capacity = (after - 1) * ordinary_cap + last_cap if after else torch.zeros_like(inv)
    needed_now = (inv - future_capacity).clamp_min(0)
    market = torch.minimum(torch.maximum(wanted_market, needed_now), cap)
    limit = torch.minimum(wanted_limit, (cap - market).clamp_min(0))
    return "split", market, limit, level.clamp(1, env.K)


def walk_depth(sizes, prices, skipped, requested):
    """Price a market order after depletion, including the worst-price overflow.

    A shared boundary between adjacent levels prevents gaps or double counting
    from subtracting separately rounded float32 cumulative volumes.
    """
    boundaries = sizes.double().cumsum(1)
    starts = torch.cat([torch.zeros_like(boundaries[:, :1]), boundaries[:, :-1]], 1)
    lo = skipped.double()[:, None]
    hi = lo + requested.double()[:, None]
    filled = (torch.minimum(boundaries, hi) - torch.maximum(starts, lo)).clamp_min(0)
    overflow = (requested.double() - filled.sum(1)).clamp_min(0)
    cash = (filled * prices).sum(1) + overflow * prices[:, -1]
    return filled.to(requested.dtype), cash.to(requested.dtype), requested
