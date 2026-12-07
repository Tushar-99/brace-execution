"""Optional CPU kernel for the registered recorded-flow replay (Numba 0.61).

The outer driver draws the same PyTorch uniforms, including padding at the end
of each decision interval. Only the per-event book transition is compiled.
The original tensor implementation remains the reference for other fill rules.
"""
from collections import namedtuple

import numpy as np
import torch
from numba import njit

State = namedtuple("State", "q pref t ag_lvl ag_vol ag_inv ag_ahead fill_vol fill_cash "
                   "ep_events ep_trade_vol ep_signed bg_mvol bg_mcash flow_ema "
                   "n_evt_kind tsl_trade last_type")
Tape = namedtuple("Tape", "t j v q p")

@njit(cache=True)
def _stops(times, starts, ends, targets):
    stops = starts.copy()
    for b in range(len(starts)):
        start, end = starts[b], ends[b]
        if not 0 <= start <= end <= len(times):
            raise ValueError("invalid episode offsets")
        stops[b] += np.searchsorted(times[start:end], targets[b], side="right")
    return stops

@njit(cache=True, boundscheck=True)
def _advance(s, tape, ptr, stops, uniforms):
    k = s.q.shape[1] // 2
    zero, half = np.float32(0), np.float32(0.5)
    tol = np.float32(1e-6)
    for b in range(len(ptr)):
        n = min(stops[b] - ptr[b], uniforms.shape[0])
        for i in range(n):
            row = ptr[b] + i
            event, size = tape.j[row], tape.v[row]
            level = s.ag_lvl[b]
            trade = False
            if event >= 0:
                if event > 4 * k + 1:
                    raise ValueError("unknown replay event type")
                kind = min(event // (2 * k), 2)
                s.n_evt_kind[b, kind] += np.float32(1)
                s.ep_events[b] += np.float32(1)
                s.last_type[b] = event
                if kind == 1:
                    qi = event - 2 * k
                    if level > 0 and qi == k + level - 1:
                        bg = max(s.q[b, qi] - s.ag_vol[b], zero)
                        if uniforms[i, b] * max(bg, tol) < s.ag_ahead[b]:
                            s.ag_ahead[b] = max(zero, s.ag_ahead[b] - min(size, bg))
                elif kind == 2:
                    side = event - 4 * k
                    for first in range(k):
                        cur = s.q[b, side * k + first]
                        if cur <= 0:
                            continue
                        trade = True
                        vol = min(size, cur)
                        if side == 1 and level == first + 1:
                            fill = min(max(zero, vol - s.ag_ahead[b]), s.ag_vol[b])
                            s.ag_ahead[b] = max(zero, s.ag_ahead[b] - vol)
                            s.ag_vol[b] -= fill
                            s.ag_inv[b] -= fill
                            s.fill_vol[b] += fill
                            s.fill_cash[b] += fill * (s.pref[b] + np.float32(level) - half)
                        sign = np.float32(1 if side else -1)
                        s.ep_trade_vol[b] += vol
                        s.bg_mvol[b] += vol
                        s.bg_mcash[b] += vol * (s.pref[b] + sign * (np.float32(first) + half))
                        s.ep_signed[b] += sign * vol
                        s.flow_ema[b] = np.float32(.9) * s.flow_ema[b] + np.float32(.1) * sign * vol
                        break
            # The recorded book supersedes the background book after each event.
            # The agent keeps a resting order at its original absolute price.
            newp = tape.p[row]
            if level > 0 and s.ag_vol[b] <= tol:
                level = 0
            if level > 0:
                level -= int(np.rint(newp - s.pref[b]))
                if level < 1 or level > k:
                    level = 0
                    s.ag_vol[b] = s.ag_ahead[b] = zero
            s.q[b, :] = tape.q[row, :]
            if level > 0:
                qi = k + level - 1
                s.ag_ahead[b] = min(s.ag_ahead[b], s.q[b, qi])
                s.q[b, qi] += s.ag_vol[b]
            s.ag_lvl[b] = level
            s.pref[b] = newp
            s.tsl_trade[b] = zero if trade else s.tsl_trade[b] + max(zero, tape.t[row] - s.t[b])
            s.t[b] = tape.t[row]
        ptr[b] += n
        # Even a masked step calls _agent_fill(0) in the reference.
        if n < uniforms.shape[0] and s.ag_vol[b] <= tol:
            s.ag_lvl[b] = 0


def run_until(sim, t_end):
    """Advance the CPU book, retaining tensor snapshots from earlier decisions."""
    ptr = sim.mst["ptr"].clone()
    tape = Tape(*(getattr(sim, "R_" + key).numpy() for key in Tape._fields))
    stops = _stops(tape.t, ptr.numpy(), sim.R_end.numpy(), t_end.numpy())
    needed = int((stops - ptr.numpy()).max())
    steps = max(1, (needed + sim.block - 1) // sim.block) * sim.block
    tensors = [getattr(sim, name).clone() for name in State._fields]
    state = State(*(tensor.numpy() for tensor in tensors))
    # Bound the uniform buffer independently of the longest episode.
    for offset in range(0, steps, 256):
        draws = torch.rand(min(256, steps - offset), sim.B, device="cpu")
        _advance(state, tape, ptr.numpy(), stops, draws.numpy())
    for name, tensor in zip(State._fields, tensors):
        setattr(sim, name, tensor)
    sim.mst["ptr"] = ptr
    sim.t = torch.maximum(sim.t, t_end)
    sim.n_steps += steps
    return steps
