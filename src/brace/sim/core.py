"""Vectorised continuous-time event simulator for B parallel limit order books (PyTorch, GPU).

Book state: K queues per side in AES units relative to a reference price p_ref (in coarse
ticks w), Huang, Lehalle & Rosenbaum (2015). Background order flow comes from a pluggable
`FlowModel` (QR, QR-R, Hawkes, ...). The agent (a seller) interacts through market orders that
walk the bid side and through one resting sell limit order with tracked queue position.

Key design points (PDF 7.3):
  * event simulation: waiting time from the total intensity, type in proportion to intensities;
    the per-epoch loop runs fixed-length blocks with masking and a hard cap (overflow logged);
  * the background-event step is branch-free and captured as a CUDA graph (blocks of steps),
    which removes Python/dispatch overhead on this CPU-bound machine;
  * the agent's own trades are fed to the flow model as anonymous events (exchangeability);
  * price-time priority: the agent joins the back of the queue; background cancellations hit the
    volume ahead of it with probability ahead/background (uniform over the queue, assumption 5);
  * artifacts for E6 are injected here and switched on by `artifacts`.
Randomness uses the default CUDA generator (graph-safe); `reset()` seeds it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

GLOBAL_TABLE_FIELDS = ("size_edges",)
STATE_NAMES = ["q", "pref", "t", "flow_ema", "tsl_trade", "last_type", "ag_inv", "ag_vol", "ag_ahead",
               "ag_lvl", "fill_vol", "fill_cash", "ep_events", "ep_trade_vol", "ep_signed", "stale",
               "forced", "occ_low", "occ_tot", "n_evt_kind", "bg_mvol", "bg_mcash"]


# ----------------------------------------------------------------------------- helpers
def type_layout(K: int):
    """Queue index for each event type (L/C) and side/kind arrays."""
    nT = 4 * K + 2
    qidx = torch.zeros(nT, dtype=torch.long)
    kind = torch.zeros(nT, dtype=torch.long)     # 0 L, 1 C, 2 M
    side = torch.zeros(nT, dtype=torch.long)     # 0 bid, 1 ask
    for j in range(nT):
        if j < 2 * K:
            qidx[j], kind[j], side[j] = j, 0, j // K
        elif j < 4 * K:
            qidx[j], kind[j], side[j] = j - 2 * K, 1, (j - 2 * K) // K
        else:
            s = j - 4 * K
            qidx[j], kind[j], side[j] = s * K, 2, s
    return nT, qidx, kind, side


def onehot(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Sync-free one-hot (F.one_hot validates indices with a device->host copy)."""
    return (idx.unsqueeze(-1) == torch.arange(n, device=idx.device)).float()


def sample_cdf(cdf: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """cdf [B, n] increasing to 1, u [B] -> index [B]."""
    return (cdf < u.unsqueeze(-1)).sum(-1).clamp_(max=cdf.shape[-1] - 1)


def categorical(w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    c = torch.cumsum(w, -1)
    return (c < (u * c[:, -1]).unsqueeze(-1)).sum(-1).clamp_(max=w.shape[-1] - 1)


def expm_small(M: torch.Tensor, squarings: int = 14, order: int = 8) -> torch.Tensor:
    """Batched matrix exponential by scaling and squaring with a fixed Taylor order (graph-safe)."""
    dt = M.dtype
    A = M.double() / (2.0 ** squarings)                 # float64: squaring amplifies roundoff
    I = torch.eye(M.shape[-1], device=M.device, dtype=torch.float64).expand_as(A)
    E, term = I.clone(), I.clone()
    for k in range(1, order + 1):
        term = term @ A / k
        E = E + term
    for _ in range(squarings):
        E = E @ E
    return E.to(dt)


@dataclass
class AssetTables:
    """Per-asset calibrated quantities, stacked over assets (A)."""
    names: list
    lam_qr: torch.Tensor          # [A, nT, n_max+1]
    inv_cdf: torch.Tensor         # [A, K, n_max+1]
    inv_move_cdf: torch.Tensor    # [A, n_max+1]
    size_cdf: torch.Tensor        # [A, 3, n_size_bins] cdf over global size bins
    theta: torch.Tensor           # [A]
    theta_reinit: torch.Tensor    # [A]
    tick_bps: torch.Tensor        # [A] bps per coarse tick
    aes: torch.Tensor             # [A] shares
    vd_units: torch.Tensor        # [A] daily volume in AES units
    sigma_d: torch.Tensor         # [A]
    event_rate: torch.Tensor      # [A] QR events per second
    large_tick: torch.Tensor      # [A] float 0/1
    init_states: list             # per-asset tensor [n_states, 2K] of empirical book states
    c_stab: torch.Tensor          # [A] stationarity correction on cancellations above n_med
    n_med: torch.Tensor           # [A] median best-queue size
    size_edges: torch.Tensor      # [n_size_bins+1] AES units
    n_max: int
    size_max: int
    K: int

    def to(self, dev):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.to(dev)
            elif k == "init_states":
                d[k] = [s.to(dev) for s in v]
            else:
                d[k] = v
        return AssetTables(**d)

    def subset(self, idx: list):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor) and k not in GLOBAL_TABLE_FIELDS:
                d[k] = v[idx]
            elif k in ("init_states", "names"):
                d[k] = [v[i] for i in idx]
            else:
                d[k] = v
        return AssetTables(**d)

    def clone(self):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.clone()
            elif isinstance(v, list):
                d[k] = list(v)
            else:
                d[k] = v
        return AssetTables(**d)


# ----------------------------------------------------------------------------- flow model base
class FlowModel(torch.nn.Module):
    """Background order-flow model. Subclasses define `rates`; `decaying` models use thinning.
    All methods used inside `step_event` must be branch-free and sync-free (CUDA graphs)."""
    decaying = False
    has_score = False      # supports adversary score-function statistics

    def init_state(self, sim: "LOBSim") -> dict:
        return {}

    def rates(self, st: dict, sim: "LOBSim") -> torch.Tensor:
        raise NotImplementedError

    def decay_rates(self, st: dict, sim: "LOBSim", dt: torch.Tensor) -> torch.Tensor:
        return self.rates(st, sim)

    def sample_sizes(self, st: dict, sim: "LOBSim", j: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        kind = sim.kind_of[j]
        cdf = sim.tab.size_cdf[sim.asset, kind]          # [B, n_bins]
        return sim.size_from_bin(sample_cdf(cdf, u))

    def sample_event(self, st: dict, sim: "LOBSim", t_left: torch.Tensor):
        """Return (dt, j, valid). valid=False means no event before t_left (or a rejection)."""
        lam = self.rates(st, sim)
        tot = lam.sum(-1).clamp_min(1e-9)
        dt = -torch.log(sim.rand().clamp_min(1e-12)) / tot
        if self.decaying:
            lam2 = self.decay_rates(st, sim, dt)
            tot2 = lam2.sum(-1)
            acc = sim.rand() * tot < tot2
            j = categorical(lam2, sim.rand())
            valid = acc & (dt < t_left)
        else:
            j = categorical(lam, sim.rand())
            valid = dt < t_left
        return dt, j, valid

    def observe(self, st: dict, sim: "LOBSim", j: torch.Tensor, v: torch.Tensor,
                dt: torch.Tensor, valid: torch.Tensor, agent: bool = False) -> None:
        return None

    def privileged(self, st: dict, sim: "LOBSim") -> torch.Tensor:
        return torch.zeros(sim.B, 0, device=sim.dev)


# ----------------------------------------------------------------------------- simulator
class LOBSim:
    def __init__(self, tab: AssetTables, model: FlowModel, B: int, asset_idx: torch.Tensor,
                 device="cuda", seed: int = 0, artifacts: dict | None = None,
                 score: bool = False, track_occupancy: torch.Tensor | None = None,
                 use_graph: bool = True, block: int = 32):
        self.tab, self.model, self.B, self.dev = tab, model, B, torch.device(device)
        self.K = tab.K
        self.nT, qidx, kind, side = type_layout(self.K)
        self.qidx, self.kind_of, self.side_of = qidx.to(self.dev), kind.to(self.dev), side.to(self.dev)
        self.asset = asset_idx.to(self.dev).long()
        self.seed = int(seed)
        self.art = artifacts or {}
        self.score = score
        self.occ_table = track_occupancy.to(self.dev) if track_occupancy is not None else None
        self.ar = torch.arange(B, device=self.dev)
        self.use_graph = use_graph and self.dev.type == "cuda"
        self.record_len = 0                 # >0: record (dt, type, size, b1, a1, pref) per event step in-graph
        self.cancel_mode = (artifacts or {}).get("cancel_mode", "uniform")   # queue-position assumption (E12)
        self.block = block
        self.graph = None
        self.t_end_buf = torch.zeros(B, device=self.dev)

    # -------------------------------------------------------------- randomness
    def rand(self):
        return torch.rand(self.B, device=self.dev)

    def randn(self):
        return torch.randn(self.B, device=self.dev)

    def size_from_bin(self, b: torch.Tensor) -> torch.Tensor:
        e = self.tab.size_edges
        lo, hi = e[b], e[b + 1]
        return lo + (hi - lo) * self.rand()

    # -------------------------------------------------------------- state
    def reset(self):
        # fresh randomness on every reset; identical seeds across methods give common random numbers
        self._n_resets = getattr(self, "_n_resets", -1) + 1
        torch.manual_seed(self.seed * 100003 + self._n_resets)
        torch.cuda.manual_seed_all(self.seed * 100003 + self._n_resets)
        B, K, dev = self.B, self.K, self.dev
        q = torch.zeros(B, 2 * K, device=dev)
        for a in range(len(self.tab.names)):
            m = self.asset == a
            n = int(m.sum())
            if n == 0:
                continue
            S = self.tab.init_states[a]
            idx = torch.randint(0, S.shape[0], (n,), device=dev)
            q[m] = S[idx].float()
        z = torch.zeros(B, device=dev)
        vals = {"q": q, "pref": z.clone(), "t": z.clone(), "flow_ema": z.clone(), "tsl_trade": z.clone(),
                "last_type": torch.full((B,), -1, dtype=torch.long, device=dev),
                "ag_inv": z.clone(), "ag_vol": z.clone(), "ag_ahead": z.clone(),
                "ag_lvl": torch.zeros(B, dtype=torch.long, device=dev),
                "fill_vol": z.clone(), "fill_cash": z.clone(), "ep_events": z.clone(),
                "ep_trade_vol": z.clone(), "ep_signed": z.clone(), "stale": z.clone(), "forced": z.clone(),
                "occ_low": z.clone(), "occ_tot": z.clone(), "n_evt_kind": torch.zeros(B, 3, device=dev),
                "bg_mvol": z.clone(), "bg_mcash": z.clone()}
        first = not hasattr(self, "_static")
        if first:
            self._static = vals
            for k, v in vals.items():
                setattr(self, k, v)
            self.mst = self.model.init_state(self)
            self._mstatic = dict(self.mst)
        else:
            self._bind_static()
            for k, v in vals.items():
                self._static[k].copy_(v)
            new = self.model.init_state(self)
            for k, v in new.items():
                self._mstatic[k].copy_(v)
            self.mst = dict(self._mstatic)
        if self.score:
            self.model.reset_score(self)
        if self.record_len:
            if getattr(self, "rec", None) is None:
                self.rec = torch.zeros(6, self.record_len, B, device=dev)
                self.rec_i = torch.zeros(1, dtype=torch.long, device=dev)
            else:
                self.rec.zero_()
                self.rec_i.zero_()
        self.n_overflow = 0
        self.n_steps = 0
        return self

    def _bind_static(self):
        """Copy any re-bound state tensors back into the static buffers used by the CUDA graph."""
        for k in STATE_NAMES:
            cur = getattr(self, k)
            st = self._static[k]
            if cur is not st:
                st.copy_(cur)
                setattr(self, k, st)
        for k, st in self._mstatic.items():
            cur = self.mst[k]
            if cur is not st:
                st.copy_(cur)
                self.mst[k] = st

    # -------------------------------------------------------------- draws
    def _draw_inv(self, level: int, positive: bool = False):
        cdf = self.tab.inv_cdf[self.asset, level]
        n = sample_cdf(cdf, self.rand()).float()
        return n.clamp_min(1.0) if positive else n

    def _draw_new(self, positive: bool = False):
        n = sample_cdf(self.tab.inv_move_cdf[self.asset], self.rand()).float()
        return n.clamp_min(1.0) if positive else n

    # -------------------------------------------------------------- price dynamics (branch-free)
    def _depletion2(self, dep_b: torch.Tensor, dep_a: torch.Tensor):
        """Envs in dep_b (dep_a) just emptied the best bid (ask) queue. With probability theta the
        reference price moves one coarse tick away from the depleted side (queues shift; with
        probability theta_reinit the book is redrawn from the invariant distribution); otherwise a
        new queue appears at the same price. All draws are batched (few kernels, graph-safe)."""
        K, B = self.K, self.B
        dep = dep_b | dep_a
        theta = self.tab.theta[self.asset]
        if self.art.get("stale_price"):
            theta = torch.where(self.stale > 0, torch.zeros_like(theta), theta)
        u = torch.rand(B, 2 * K + 4, device=self.dev)
        move = dep & (u[:, 0] < theta)
        refill = dep & ~move
        reinit = move & (u[:, 1] < self.tab.theta_reinit[self.asset])
        shift = move & ~reinit
        newq = sample_cdf(self.tab.inv_move_cdf[self.asset], u[:, 2]).float()
        deepK = sample_cdf(self.tab.inv_cdf[self.asset, K - 1], u[:, 3]).float()
        cdf = self.tab.inv_cdf[self.asset]                                   # [B, K, n+1]
        cdf2 = torch.cat([cdf, cdf], 1)                                      # [B, 2K, n+1]
        redraw = (cdf2 < u[:, 4:].unsqueeze(-1)).sum(-1).float()            # [B, 2K]
        q = self.q
        # refill at the same price
        bi = torch.where(dep_a, torch.full_like(self.ag_lvl, K), torch.zeros_like(self.ag_lvl))
        cur = q[self.ar, bi]
        q[self.ar, bi] = torch.where(refill, newq.clamp_min(1.0), cur)
        nq, dk = newq.unsqueeze(-1), deepK.unsqueeze(-1)
        up_book = torch.cat([nq, q[:, 0:K - 1], q[:, K + 1:2 * K], dk], -1)     # price up
        dn_book = torch.cat([q[:, 1:K], dk, nq, q[:, K:2 * K - 1]], -1)         # price down
        shifted = torch.where(dep_a.unsqueeze(-1), up_book, dn_book)
        self.q = torch.where(shift.unsqueeze(-1), shifted, torch.where(reinit.unsqueeze(-1), redraw, q))
        step = torch.where(dep_a, 1.0, -1.0)
        self.pref = self.pref + torch.where(move, step, torch.zeros_like(step))
        lvl = self.ag_lvl + torch.where(dep_a, -1, 1)
        has = self.ag_lvl > 0
        out = (shift & has & ((lvl < 1) | (lvl > K))) | (reinit & has)
        self.ag_lvl = torch.where(shift & has, lvl.clamp(0, K), self.ag_lvl)
        self.ag_lvl = torch.where(out, torch.zeros_like(lvl), self.ag_lvl)
        self.ag_vol = torch.where(out, torch.zeros_like(self.ag_vol), self.ag_vol)

    def _depletion(self, side_mask: torch.Tensor, side: int):
        z = torch.zeros_like(side_mask)
        if side == 0:
            self._depletion2(side_mask, z)
        else:
            self._depletion2(z, side_mask)

    # -------------------------------------------------------------- event application (branch-free)
    def _apply(self, j: torch.Tensor, v: torch.Tensor, valid: torch.Tensor):
        K = self.K
        kind = self.kind_of[j]
        side = self.side_of[j]
        qi = self.qidx[j]
        isL, isC, isM = valid & (kind == 0), valid & (kind == 1), valid & (kind == 2)
        levels = self.q.view(self.B, 2, K)[self.ar, side]               # [B, K]
        nonempty = levels > 0
        anyne = nonempty.any(-1)
        first = nonempty.float().argmax(-1)
        qi = torch.where(isM, side * K + first, qi)
        isM = isM & anyne
        cur = self.q[self.ar, qi]
        agent_here = (self.ag_lvl > 0) & (qi == K + self.ag_lvl - 1)
        agv = torch.where(agent_here, self.ag_vol, torch.zeros_like(self.ag_vol))
        bg = (cur - agv).clamp_min(0)
        vC = torch.minimum(v, bg)
        vM = torch.minimum(v, cur)
        eta = self.art.get("fill_eta")
        skip = None
        if eta is not None:
            # amendment A12 (fill-calibrated simulator): a market buy that reaches the policy's resting order (beyond the
            # volume ahead) trades with it with probability eta[stock]; otherwise it trades with other liquidity at that
            # price (hidden orders, orders at finer exchange ticks inside the coarse level): the volume ahead is consumed,
            # the policy's order keeps its volume, and the market buy takes at most the queue's background volume
            skip = isM & agent_here & (v > self.ag_ahead) & (self.rand() >= eta[self.asset])
            vM = torch.where(skip, torch.minimum(v, bg), vM)
        zero = torch.zeros_like(v)
        dv = torch.where(isL, v, torch.where(isC, -vC, torch.where(isM, -vM, zero)))
        newq = (cur + dv).clamp_min(0)
        self.q[self.ar, qi] = newq
        # cancellations ahead of the agent with probability ahead / background
        c_here = isC & agent_here
        if self.cancel_mode == "never":            # cancellations always behind the agent (optimistic)
            hit = torch.zeros_like(c_here)
        elif self.cancel_mode == "always":         # cancellations always ahead (pessimistic)
            hit = c_here
        else:                                      # uniform over the queue (assumption 5)
            hit = c_here & (self.rand() * bg.clamp_min(1e-6) < self.ag_ahead)
        self.ag_ahead = torch.where(hit, (self.ag_ahead - vC).clamp_min(0), self.ag_ahead)
        # market buy reaching the agent's level: volume ahead first, then the agent
        m_here = isM & agent_here
        fill_m = m_here if skip is None else (m_here & ~skip)
        fill = torch.where(fill_m, (vM - self.ag_ahead).clamp_min(0).minimum(self.ag_vol), zero)
        self.ag_ahead = torch.where(m_here, (self.ag_ahead - vM).clamp_min(0), self.ag_ahead)
        self._agent_fill(fill, self.pref + self.ag_lvl.float() - 0.5)
        executed = torch.where(isM, vM, torch.where(isC, vC, torch.where(isL, v, zero)))
        dep_b = valid & (qi == 0) & (newq <= 0) & (cur > 0)
        dep_a = valid & (qi == K) & (newq <= 0) & (cur > 0)
        sgn = torch.where(side == 1, 1.0, -1.0)
        tv = torch.where(isM, vM, zero)
        self.ep_trade_vol = self.ep_trade_vol + tv
        # v3 W3b: background market trades and their prices (first non-empty level, pre-event reference) -> VWAP
        self.bg_mvol = self.bg_mvol + tv
        self.bg_mcash = self.bg_mcash + tv * (self.pref + sgn * (first.float() + 0.5))
        self.ep_signed = self.ep_signed + sgn * tv
        self.flow_ema = torch.where(isM, 0.9 * self.flow_ema + 0.1 * sgn * vM, self.flow_ema)
        self.n_evt_kind = self.n_evt_kind + onehot(kind, 3) * valid.float().unsqueeze(-1)
        self._depletion2(dep_b, dep_a)
        return executed, qi, isM

    def _agent_fill(self, fill: torch.Tensor, price: torch.Tensor):
        self.ag_vol = self.ag_vol - fill
        self.ag_inv = self.ag_inv - fill
        self.fill_vol = self.fill_vol + fill
        self.fill_cash = self.fill_cash + fill * price
        done = (self.ag_lvl > 0) & (self.ag_vol <= 1e-6)
        self.ag_lvl = torch.where(done, torch.zeros_like(self.ag_lvl), self.ag_lvl)

    # -------------------------------------------------------------- one background event
    def step_event(self, t_end: torch.Tensor):
        active = self.t < t_end
        t_left = (t_end - self.t).clamp_min(0)
        dt, j, valid = self.model.sample_event(self.mst, self, t_left)
        if self.art.get("deterministic_flow"):          # artifact (c)
            f = active & (self.forced > 0)
            j = torch.where(f, torch.full_like(j, 4 * self.K + 1), j)
            valid = torch.where(f, dt < t_left, valid)
            self.forced = torch.where(f & valid, (self.forced - 1).clamp_min(0), self.forced)
        valid = valid & active
        dt_eff = torch.where(active, torch.minimum(dt, t_left), torch.zeros_like(dt))
        v = self.model.sample_sizes(self.mst, self, j, self.rand())
        if self.score:
            self.model.accum_score(self.mst, self, j, dt_eff, valid, active)
        executed, qi, isM = self._apply(j, v, valid)
        self.model.observe(self.mst, self, j, executed, dt_eff, valid)
        self.t = self.t + dt_eff
        self.tsl_trade = torch.where(isM, torch.zeros_like(dt_eff), self.tsl_trade + dt_eff)
        self.last_type = torch.where(valid, j, self.last_type)
        self.ep_events = self.ep_events + valid.float()
        if self.art.get("stale_price"):
            self.stale = (self.stale - valid.float()).clamp_min(0)
        if self.art.get("deep_fill"):                   # artifact (d)
            lucky = valid & (self.ag_lvl >= 2) & (self.rand() < self.art["deep_fill"])
            fill = torch.where(lucky, self.ag_vol, torch.zeros_like(self.ag_vol))
            self._agent_fill(fill, self.pref + self.ag_lvl.float() - 0.5)
        if self.record_len:
            row = torch.stack([torch.where(valid, dt_eff, -dt_eff), torch.where(valid, j.float(), -1.0 * torch.ones_like(dt_eff)),
                               v, self.q[:, 0], self.q[:, self.K], self.pref], 0).unsqueeze(1)
            idx = self.rec_i.clamp(max=self.record_len - 1)
            self.rec.index_copy_(1, idx, row)
            self.rec_i += 1
        if self.occ_table is not None:
            nb = self.occ_table.shape[-1]
            b1 = self.q[:, 0].clamp(0, nb - 1).long()
            a1 = self.q[:, self.K].clamp(0, nb - 1).long()
            low = self.occ_table[self.asset, b1, a1]
            self.occ_low = self.occ_low + torch.where(valid, low, torch.zeros_like(low))
            self.occ_tot = self.occ_tot + valid.float()

    def _capture(self):
        self._bind_static()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):                       # warm-up (real, valid simulation steps)
                self.step_event(self.t_end_buf)
                self._bind_static()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        pre = {k: getattr(self, k) for k in STATE_NAMES}
        mpre = dict(self.mst)
        with torch.cuda.graph(g):
            for _ in range(self.block):
                self.step_event(self.t_end_buf)
            for k in STATE_NAMES:
                pre[k].copy_(getattr(self, k))
            for k in mpre:
                mpre[k].copy_(self.mst[k])
        for k in STATE_NAMES:
            setattr(self, k, pre[k])
        self.mst = dict(mpre)
        self.graph = g

    def run_until(self, t_end: torch.Tensor, cap: int):
        """Simulate background flow until every env reaches t_end (or `cap` steps)."""
        steps = 0
        if self.use_graph:
            self._bind_static()
            self.t_end_buf.copy_(t_end)
            if self.graph is None:
                self._capture()
            while steps < cap:
                self.graph.replay()
                steps += self.block
                if not bool((self.t < self.t_end_buf - 1e-9).any()):
                    break
        else:
            while steps < cap:
                for _ in range(self.block):
                    self.step_event(t_end)
                steps += self.block
                if not bool((self.t < t_end - 1e-9).any()):
                    break
        self.n_steps += steps
        over = self.t < t_end - 1e-9
        if bool(over.any()):
            self.n_overflow += int(over.sum())
            dt = (t_end - self.t).clamp_min(0)       # Markov models: jump the clock to the epoch end
            self.model.observe(self.mst, self, torch.zeros_like(self.asset), torch.zeros_like(dt), dt,
                               torch.zeros_like(over))
            self.t = torch.maximum(self.t, t_end)
        return steps

    # -------------------------------------------------------------- agent actions (eager)
    def agent_cancel(self):
        K = self.K
        has = self.ag_lvl > 0
        qi = (K + self.ag_lvl - 1).clamp(K, 2 * K - 1)
        cur = self.q[self.ar, qi]
        rem = torch.where(has, self.ag_vol, torch.zeros_like(self.ag_vol))
        newq = (cur - rem).clamp_min(0)
        self.q[self.ar, qi] = newq
        j = 3 * K + self.ag_lvl.clamp_min(1) - 1          # anonymous C_ask at that level
        self.model.observe(self.mst, self, j, rem, torch.zeros_like(rem), has, agent=True)
        self.ag_lvl = torch.zeros_like(self.ag_lvl)
        self.ag_vol = torch.zeros_like(self.ag_vol)
        self.ag_ahead = torch.zeros_like(self.ag_ahead)
        self._depletion(has & (qi == K) & (cur > 0) & (newq <= 0), 1)

    def agent_limit(self, size: torch.Tensor, level: torch.Tensor, mask: torch.Tensor):
        """Post a sell limit order of `size` at ask level `level` (1..K)."""
        K = self.K
        m = mask & (size > 0)
        qi = (K + level - 1).clamp(K, 2 * K - 1)
        cur = self.q[self.ar, qi]
        # artifact queue_front (follow-up FU3): the agent's order is placed at the front of its queue
        ahead = torch.zeros_like(cur) if self.art.get("queue_front") else cur
        self.ag_ahead = torch.where(m, ahead, self.ag_ahead)
        self.ag_vol = torch.where(m, size, self.ag_vol)
        self.ag_lvl = torch.where(m, level, self.ag_lvl)
        self.q[self.ar, qi] = torch.where(m, cur + size, cur)
        self.model.observe(self.mst, self, K + level - 1, size, torch.zeros_like(size), m, agent=True)
        if self.art.get("deterministic_flow"):
            self.forced = torch.where(m & (level == 1), torch.full_like(self.forced, 5.0), self.forced)

    def agent_buy_market(self, size: torch.Tensor, mask: torch.Tensor, max_walk: int = 12):
        """Buy `size` units at market walking the ask side (round-trip probes only).
        Returns the cash paid (coarse ticks x units)."""
        K = self.K
        rem = torch.where(mask, size, torch.zeros_like(size))
        paid = torch.zeros_like(rem)
        zero = torch.zeros_like(rem)
        for _ in range(max_walk):
            act = rem > 1e-9
            if not bool(act.any()):
                break
            asks = self.q[:, K:]
            nonempty = asks > 0
            any_ne = nonempty.any(-1)
            first = nonempty.float().argmax(-1)
            beyond = act & ~any_ne
            paid = paid + torch.where(beyond, rem * (self.pref + K + 0.5), zero)
            rem = torch.where(beyond, zero, rem)
            act = act & any_ne
            cur = asks[self.ar, first]
            c = torch.where(act, torch.minimum(rem, cur), zero)
            paid = paid + c * (self.pref + first.float() + 0.5)
            rem = rem - c
            newq = cur - c
            self.q[self.ar, K + first] = torch.where(act, newq, cur)
            j = torch.full_like(first, 4 * K + 1)          # anonymous M_ask
            self.model.observe(self.mst, self, j, c, torch.zeros_like(c), act, agent=True)
            self.flow_ema = torch.where(act, 0.9 * self.flow_ema + 0.1 * c, self.flow_ema)
            self._depletion(act & (first == 0) & (newq <= 0) & (cur > 0), 1)
        paid = paid + rem * (self.pref + K + 0.5)
        return paid

    def agent_market(self, size: torch.Tensor, mask: torch.Tensor, max_walk: int = 12):
        """Sell `size` units at market, walking the bid queues (with depletion dynamics)."""
        K = self.K
        rem = torch.where(mask, size, torch.zeros_like(size))
        snapshot = (self.q.clone(), self.pref.clone()) if self.art.get("instant_refill") else None
        zero = torch.zeros_like(rem)
        for _ in range(max_walk):
            act = rem > 1e-9
            if not bool(act.any()):
                break
            bids = self.q[:, :K]
            nonempty = bids > 0
            any_ne = nonempty.any(-1)
            first = nonempty.float().argmax(-1)
            beyond = act & ~any_ne                      # nothing visible: fill one level past the window
            px_b = self.pref - (K + 0.5)
            self.fill_vol = self.fill_vol + torch.where(beyond, rem, zero)
            self.fill_cash = self.fill_cash + torch.where(beyond, rem * px_b, zero)
            self.ag_inv = self.ag_inv - torch.where(beyond, rem, zero)
            rem = torch.where(beyond, zero, rem)
            act = act & any_ne
            cur = bids[self.ar, first]
            c = torch.where(act, torch.minimum(rem, cur), zero)
            price = self.pref - (first.float() + 0.5)
            self.fill_vol = self.fill_vol + c
            self.fill_cash = self.fill_cash + c * price
            self.ag_inv = self.ag_inv - c
            rem = rem - c
            newq = cur - c
            self.q[self.ar, first] = torch.where(act, newq, cur)
            j = torch.full_like(first, 4 * K)             # anonymous M_bid
            self.model.observe(self.mst, self, j, c, torch.zeros_like(c), act, agent=True)
            self.ep_trade_vol = self.ep_trade_vol + c
            self.ep_signed = self.ep_signed - c
            self.flow_ema = torch.where(act, 0.9 * self.flow_ema - 0.1 * c, self.flow_ema)
            self.tsl_trade = torch.where(act, torch.zeros_like(self.tsl_trade), self.tsl_trade)
            self._depletion(act & (first == 0) & (newq <= 0) & (cur > 0), 0)
        px_b = self.pref - (K + 0.5)
        self.fill_vol = self.fill_vol + rem
        self.fill_cash = self.fill_cash + rem * px_b
        self.ag_inv = self.ag_inv - rem
        if snapshot is not None:          # artifact (a): instant refill, no price impact
            m = (mask & (size > 0)).unsqueeze(-1)
            self.q = torch.where(m, snapshot[0], self.q)
            self.pref = torch.where(m.squeeze(-1), snapshot[1], self.pref)
        if self.art.get("stale_price"):
            self.stale = torch.where(mask & (size > 0), torch.full_like(self.stale, float(self.art["stale_price"])),
                                     self.stale)
