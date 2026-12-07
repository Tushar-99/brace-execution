"""Decision-epoch execution environment on top of the event simulator (PDF 5A).

A seller liquidates Q AES units over N epochs of length T/N. Action a_k = (u_k, delta_k):
participation u from U (multiples of the TWAP slice Q/N) and placement delta in
{MO, L1, L2, L3}; action 0 = wait. Any resting limit order is cancelled at the next decision.
After the last epoch the remaining inventory is sold by a forced market order (q_N = 0).

Implementation shortfall of a sell, in bps of arrival value (positive = cost):
    IS = 1e4 (Q p0 - sum_f p_f v_f) / (Q p0)  ~=  tick_bps * sum_f v_f (p0 - p_f) / Q   [coarse ticks]
Costs are also reported in half-spread units (hs = IS / (tick_bps / 2)), the dimensionless unit
used for rewards and the CVaR budget kappa across assets (PDF 1.1, point 5).
"""
from __future__ import annotations

import math
import os

import torch

from brace.sim.core import LOBSim, AssetTables, FlowModel, onehot

PRIV_MODEL_DIM = 16


def action_table(u_grid, n_place=4):
    """Decode table: action -> (u, placement). Action 0 is 'wait'."""
    us, ps = [0.0], [0]
    for u in u_grid[1:]:
        for p in range(n_place):
            us.append(u)
            ps.append(p)
    return torch.tensor(us), torch.tensor(ps)


class ExecEnv:
    OBS_DIM = 24

    def __init__(self, tab: AssetTables, model: FlowModel, B: int, asset_idx: torch.Tensor, cfg: dict,
                 seed: int = 0, T_sec=600.0, q_frac=0.002, kappa=None, N: int | None = None,
                 artifacts: dict | None = None, score: bool = False, occupancy=None, perturb: dict | None = None,
                 burn_in: float = 20.0, device="cuda", use_graph=True, block=32):
        ex = cfg["execution"]
        self.cfg, self.B, self.dev = cfg, B, torch.device(device)
        self.N = N or ex["N"]
        self.sim = LOBSim(tab, model, B, asset_idx, device=device, seed=seed, artifacts=artifacts, score=score,
                          track_occupancy=occupancy, use_graph=use_graph, block=block)
        self.tab = self.sim.tab
        self.K = tab.K
        self.T = self._vec(T_sec)
        self.q_frac = self._vec(q_frac)
        self.kappa = self._vec(kappa if kappa is not None else 0.0)
        self.u_tab, self.p_tab = [x.to(self.dev) for x in action_table(ex["u_grid"])]
        self.n_actions = len(self.u_tab)
        self.cap = ex["participation_cap"]
        self.fee_hs = ex.get("fee_bps", 0.0)
        self.burn_in = burn_in
        self.perturb = perturb or {}
        self.nu = torch.zeros(B, device=self.dev)       # CVaR auxiliary, set by the trainer

    def _vec(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.dev).float().expand(self.B).clone()
        return torch.full((self.B,), float(x), device=self.dev)

    # ------------------------------------------------------------------ helpers
    @property
    def asset(self):
        return self.sim.asset

    def _scales(self):
        a = self.asset
        tab = self.tab
        dt = self.T / self.N
        self.exp_epoch_vol = tab.vd_units[a] * dt / 23400.0
        self.exp_epoch_events = tab.event_rate[a] * dt
        self.sig_epoch = (tab.sigma_d[a] * torch.sqrt(dt / 23400.0) * 1e4 / tab.tick_bps[a]).clamp_min(0.05)
        self.hs_bps = 0.5 * tab.tick_bps[a]

    @torch.no_grad()
    def reset(self):
        s = self.sim.reset()
        self._scales()
        s.run_until(torch.full((self.B,), self.burn_in, device=self.dev), cap=200000)
        self.t0 = s.t.clone()
        self.p0 = s.pref.clone()
        self.v0, self.c0 = s.bg_mvol.clone(), s.bg_mcash.clone()        # v3 W3b: VWAP of the execution horizon
        self.Q = (self.q_frac * self.tab.vd_units[self.asset]).clamp_min(1.0)
        s.ag_inv = self.Q.clone()
        self.k = 0
        self.cost_ticks = torch.zeros(self.B, device=self.dev)       # cumulative (per unit Q)
        self.last = {"signed": torch.zeros(self.B, device=self.dev), "vol": torch.zeros(self.B, device=self.dev),
                     "events": torch.zeros(self.B, device=self.dev), "fillfrac": torch.zeros(self.B, device=self.dev),
                     "dpref": torch.zeros(self.B, device=self.dev), "kinds": torch.zeros(self.B, 3, device=self.dev)}
        self.child_hist = []
        self.n_mo = torch.zeros(self.B, device=self.dev)
        self.n_lim = torch.zeros(self.B, device=self.dev)
        return self.obs()

    @property
    def cost_hs(self):
        return self.cost_ticks / 0.5

    @property
    def cost_bps(self):
        return self.cost_ticks * self.tab.tick_bps[self.asset]

    @torch.no_grad()
    def obs(self) -> torch.Tensor:
        s, K = self.sim, self.K
        lq = torch.log1p(s.q.clamp_min(0)) / 4.0
        if self.perturb.get("missing_levels"):
            lq = torch.cat([lq[:, :1], torch.zeros_like(lq[:, 1:K]), lq[:, K:K + 1], torch.zeros_like(lq[:, K + 1:])], -1)
        b1, a1 = s.q[:, 0], s.q[:, K]
        imb = (b1 - a1) / (b1 + a1).clamp_min(1.0)
        ev = self.exp_epoch_vol.clamp_min(1e-3)
        o = torch.stack([
            torch.full((self.B,), (self.N - self.k) / self.N, device=self.dev),
            s.ag_inv / self.Q,
            imb,
            (s.pref - self.p0) / (self.sig_epoch * math.sqrt(self.N)),
            self.last["signed"] / ev,
            self.last["vol"] / ev,
            self.last["events"] / self.exp_epoch_events.clamp_min(1.0),
            self.last["fillfrac"],
            self.last["dpref"] / self.sig_epoch,
            self.cost_hs / 10.0,
            self.kappa / 10.0,
            self.nu / 10.0,
            self.tab.large_tick[self.asset],
            torch.log(self.tab.tick_bps[self.asset]) / 2.0,
            torch.log(self.Q / (ev * self.N)).clamp(-5, 5) / 3.0,
            ((b1 <= 0) | (a1 <= 0)).float(),
            self.last["kinds"][:, 2] / self.exp_epoch_events.clamp_min(1.0) * 10,
            torch.log1p(s.tsl_trade) / 3.0,
        ], -1)
        o = torch.cat([o, lq], -1)
        if self.perturb.get("no_aug"):        # AB-P6: no CVaR state augmentation (accrued cost, nu)
            o[:, 9] = 0.0
            o[:, 11] = 0.0
        if self.perturb.get("obs_noise"):
            o = o + self.perturb["obs_noise"] * torch.randn_like(o)
        return o

    @torch.no_grad()
    def privileged(self) -> torch.Tensor:
        s = self.sim
        pm = self.sim.model.privileged(s.mst, s)
        pm = torch.nn.functional.pad(pm, (0, max(0, PRIV_MODEL_DIM - pm.shape[1])))[:, :PRIV_MODEL_DIM]
        return torch.cat([pm, torch.log1p(s.q.clamp_min(0)) / 4.0, onehot(s.ag_lvl, self.K + 1),
                          (s.ag_ahead / 10.0).unsqueeze(-1), (s.ag_vol / 10.0).unsqueeze(-1)], -1)

    @property
    def priv_dim(self):
        return PRIV_MODEL_DIM + 2 * self.K + self.K + 1 + 2

    # ------------------------------------------------------------------ dynamics
    def _book_fills(self):
        return self.sim.fill_vol.clone(), self.sim.fill_cash.clone()

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        s, K = self.sim, self.K
        fv0, fc0 = self._book_fills()
        s.agent_cancel()
        if self.perturb.get("latency_events"):
            # decisions use stale information: the market moves on before the order arrives
            lat = int(self.perturb["latency_events"])
            far = s.t + 1e6
            for _ in range(lat):
                s.step_event(far)
        capv = self.cap * self.exp_epoch_vol * (1.0 + (self.k == self.N - 1))
        if isinstance(action, tuple) and action[0] == "split":
            # one market order plus one limit order (logistic-normal allocation baseline)
            mo, lim, lvl = action[1], action[2], action[3].long()
            tot = (mo + lim).clamp_min(1e-9)
            scale = torch.minimum(torch.ones_like(tot), torch.minimum(capv, s.ag_inv.clamp_min(0)) / tot)
            mo, lim = mo * scale, lim * scale
            child = mo + lim
            s.agent_market(mo, mo > 0)
            s.agent_limit(lim, lvl.clamp(1, K), lim > 0)
            is_mo, is_lim = mo > 0, lim > 0
        else:
            action = action.to(self.dev).long()
            u = self.u_tab[action]
            plc = self.p_tab[action]
            slice_ = self.Q / self.N
            child = torch.minimum(u * slice_, s.ag_inv.clamp_min(0))
            child = torch.minimum(child, capv)
            is_mo = (plc == 0) & (child > 0)
            is_lim = (plc > 0) & (child > 0)
            s.agent_market(child, is_mo)
            s.agent_limit(child, plc.clamp_min(1), is_lim)
        self.n_mo += is_mo.float()
        self.n_lim += is_lim.float()
        # epoch counters
        s.ep_events.zero_(); s.ep_trade_vol.zero_(); s.ep_signed.zero_(); s.n_evt_kind.zero_()
        p_start = s.pref.clone()
        fv_mid, _ = self._book_fills()
        t_end = self.t0 + (self.k + 1) * self.T / self.N
        cap = int(1.5 * float((self.tab.event_rate.max() * (self.T.max() / self.N))) + 2000)
        s.run_until(t_end, cap=cap)
        if self.k == self.N - 1:            # forced clean-up market order (q_N = 0)
            s.agent_cancel()
            rem = s.ag_inv.clamp_min(0)
            s.agent_market(rem, rem > 1e-9)
        fv1, fc1 = self._book_fills()
        dv, dc = fv1 - fv0, fc1 - fc0
        inc_ticks = (dv * self.p0 - dc) / self.Q
        if self.k == self.N - 1 and os.environ.get("BRACE_V3_OBJECTIVE") == "vwap":
            # v3 W3b (opt-in): cost against the interval VWAP of the background market trades = arrival cost - (p0 - VWAP);
            # charged at the last decision so that the observed running cost is the v2 one until then
            mv, mc = s.bg_mvol - self.v0, s.bg_mcash - self.c0
            vwap = torch.where(mv > 0, mc / mv.clamp_min(1e-9), s.pref)
            inc_ticks = inc_ticks - (self.p0 - vwap)
        self.cost_ticks = self.cost_ticks + inc_ticks
        lim_filled = (fv1 - fv_mid)
        self.last = {"signed": s.ep_signed.clone(), "vol": s.ep_trade_vol.clone(), "events": s.ep_events.clone(),
                     "fillfrac": torch.where(child > 0, (dv / child.clamp_min(1e-6)).clamp(0, 1), torch.zeros_like(child)),
                     "dpref": (s.pref - p_start), "kinds": s.n_evt_kind.clone()}
        self.child_hist.append(child)
        self.k += 1
        done = self.k >= self.N
        return self.obs(), inc_ticks / 0.5, done, {"lim_filled": lim_filled}

    def summary(self) -> dict:
        s = self.sim
        return {"is_bps": self.cost_bps, "is_hs": self.cost_hs, "completed": (s.ag_inv <= 1e-6).float(),
                "residual_inv": s.ag_inv / self.Q, "n_mo": self.n_mo, "n_lim": self.n_lim,
                "occupancy": (s.occ_low / s.occ_tot.clamp_min(1.0)) if s.occ_table is not None else None,
                "asset": self.asset, "overflow": s.n_overflow}
