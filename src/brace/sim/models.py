"""Order-flow model families (simulator families of Section 3 / experiment E5).

  QRModel          Huang et al. (2015) queue-reactive intensities (structural core)
  QRRModel         QR x exp(b tanh g(x_t, H_t)), g a GRU over anonymous events (BRACE residual),
                   with an optional adversarial perturbation delta_phi = psi(x, h) @ Phi
  HawkesModel      QR-Hawkes (Wu et al. 2019): QR + exponential self/cross excitation
  SDHawkesModel    state-dependent Hawkes (Morariu-Patrichi & Pakkanen 2022), parametric
  MDQRModel        neural Markov QR with cross-queue dependence and sizes (MDQR-lite)
  GenerativeModel  unconstrained GRU neural point process (stand-in for TRADES/MarS, A6)
  KNNModel         nearest-neighbour resampling of historical transitions (Giegrich et al.)
  ABMModel         agent-based market with strategic market maker, momentum and fundamental
                   traders (stand-in for calibrated ABIDES)
  RegimeModel      ground-truth Markov-modulated QR-Hawkes with an exact forward filter (E7)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brace.sim.core import FlowModel, categorical, sample_cdf, onehot, expm_small


# ============================================================================= features
def book_features(q: torch.Tensor, K: int) -> torch.Tensor:
    """Normalised book features [B, 2K+2]: log1p queues, L1 imbalance, empty-best flags."""
    lq = torch.log1p(q.clamp_min(0)) / 4.0
    b1, a1 = q[:, 0], q[:, K]
    imb = (b1 - a1) / (b1 + a1).clamp_min(1.0)
    return torch.cat([lq, imb.unsqueeze(-1), ((b1 <= 0) | (a1 <= 0)).float().unsqueeze(-1)], -1)


def qr_base_rates(sim, q: torch.Tensor | None = None) -> torch.Tensor:
    tab = sim.tab
    q = sim.q if q is None else q
    nmx = tab.n_max
    qq = q[:, sim.qidx]
    n = torch.where(qq > 1e-9, torch.round(qq).clamp_min(1), torch.zeros_like(qq)).clamp(0, nmx).long()
    nT = sim.nT
    flat = tab.lam_qr.reshape(-1)
    idx = sim.asset.unsqueeze(-1) * (nT * (nmx + 1)) + torch.arange(nT, device=q.device) * (nmx + 1) + n
    lam = flat[idx]
    # stationarity correction: extra cancellation pressure above the median best-queue size
    K = sim.K
    nm = tab.n_med[sim.asset].unsqueeze(-1)
    fac = 1.0 + tab.c_stab[sim.asset].unsqueeze(-1) * torch.relu(n[:, 2 * K:4 * K].float() - nm) / nm
    lam = torch.cat([lam[:, :2 * K], lam[:, 2 * K:4 * K] * fac, lam[:, 4 * K:]], -1)
    return lam


def side_has_liquidity_mask(sim) -> torch.Tensor:
    """[B, nT] mask: C at empty queue and M at an empty side have zero intensity."""
    K = sim.K
    q = sim.q
    qi = q[:, sim.qidx]
    m = torch.ones_like(qi)
    m[:, 2 * K:4 * K] = (qi[:, 2 * K:4 * K] > 0).float()
    m[:, 4 * K] = (q[:, :K].sum(-1) > 0).float()
    m[:, 4 * K + 1] = (q[:, K:].sum(-1) > 0).float()
    return m


class QRModel(FlowModel):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale     # used by E13 (+/-20% intensity mis-calibration)

    def rates(self, st, sim):
        return qr_base_rates(sim) * self.scale


# ============================================================================= residual net
class EventEncoder(nn.Module):
    """Inputs for recurrent event models: event one-hot, size, waiting time, book, asset."""
    def __init__(self, nT: int, K: int, n_assets: int, emb: int = 4):
        super().__init__()
        self.nT, self.K = nT, K
        self.asset_emb = nn.Embedding(n_assets, emb)
        self.in_dim = (nT + 1) + 2 + (2 * K + 2) + emb
        self.state_dim = (2 * K + 2) + emb

    def event_input(self, j, v, since, qpost, asset):
        oh = onehot(j.clamp_min(0), self.nT + 1)
        return torch.cat([oh, torch.log1p(v.clamp_min(0)).unsqueeze(-1) / 2.0,
                          torch.log1p(since.clamp_min(0) * 10).unsqueeze(-1) / 3.0,
                          book_features(qpost, self.K), self.asset_emb(asset)], -1)

    def state_input(self, q, asset):
        return torch.cat([book_features(q, self.K), self.asset_emb(asset)], -1)


class ResidualNet(nn.Module):
    """g(x_t, H_t): GRU over events (O(1) per event) + head on current state."""
    def __init__(self, nT, K, n_assets, hidden=32, unconstrained=False):
        super().__init__()
        self.enc = EventEncoder(nT, K, n_assets)
        self.cell = nn.GRUCell(self.enc.in_dim, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + self.enc.state_dim, 64), nn.Tanh(), nn.Linear(64, nT))
        self.hidden = hidden
        self.unconstrained = unconstrained
        if unconstrained:   # generative model also predicts sizes
            self.size_head = nn.Linear(hidden + self.enc.state_dim, 3 * 20)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def g(self, h, q, asset):
        return self.head(torch.cat([h, self.enc.state_input(q, asset)], -1))


class QRRModel(FlowModel):
    """lambda_j = lambda_j^QR(x) * exp(b * tanh(g_j + delta_j)) with delta = psi @ Phi (adversary)."""
    has_score = True

    def __init__(self, net: ResidualNet, b: float = 1.0, use_qr: bool = True, scale: float = 1.0,
                 trade_inputs: bool = True, agent_flag: bool = False):
        super().__init__()
        self.net, self.b, self.use_qr, self.scale = net, b, use_qr, scale
        self.trade_inputs, self.agent_flag = trade_inputs, agent_flag
        self.Phi = None          # adversary parameters [d_psi, nT] (None = nominal)

    # ---- psi features for the adversary: hidden state, book, flow, recency, bias
    def psi(self, st, sim):
        return torch.cat([st["h"], book_features(sim.q, sim.K), (sim.flow_ema / 5).unsqueeze(-1),
                          torch.log1p(sim.tsl_trade).unsqueeze(-1) / 3,
                          torch.ones(sim.B, 1, device=sim.dev)], -1)

    def d_psi(self, K):
        return self.net.hidden + 2 * K + 2 + 3

    def init_state(self, sim):
        return {"h": torch.zeros(sim.B, self.net.hidden, device=sim.dev),
                "since": torch.zeros(sim.B, device=sim.dev)}

    def logit(self, st, sim):
        g = self.net.g(st["h"], sim.q, sim.asset)
        if self.Phi is not None:
            g = g + self.psi(st, sim) @ self.Phi
        return g

    @torch.no_grad()
    def rates(self, st, sim):
        g = self.logit(st, sim)
        if self.use_qr:
            lam = qr_base_rates(sim) * torch.exp(self.b * torch.tanh(g))
        else:
            lam = F.softplus(g) * side_has_liquidity_mask(sim)
        return lam * self.scale

    @torch.no_grad()
    def observe(self, st, sim, j, v, dt, valid, agent=False):
        st["since"] = st["since"] + dt
        if not self.trade_inputs:
            # AB-S3: residual blind to trades -> do not feed market-order events
            valid = valid & (sim.kind_of[j] != 2)
        if agent and not self.agent_flag:
            pass   # anonymous: agent events look exactly like background events
        x = self.net.enc.event_input(torch.where(valid, j, torch.full_like(j, sim.nT)), v,
                                     st["since"], sim.q, sim.asset)
        if self.agent_flag:
            x = x.clone()
            x[:, sim.nT] = torch.where(valid, 1.0, x[:, sim.nT]) if agent else x[:, sim.nT]
        h2 = self.net.cell(x, st["h"])
        st["h"] = torch.where(valid.unsqueeze(-1), h2, st["h"])
        st["since"] = torch.where(valid, torch.zeros_like(st["since"]), st["since"])

    def sample_sizes(self, st, sim, j, u):
        if self.net.unconstrained:
            logits = self.net.size_head(torch.cat([st["h"], self.net.enc.state_input(sim.q, sim.asset)], -1))
            logits = logits.view(sim.B, 3, 20)[sim.ar, sim.kind_of[j]]
            return sim.size_from_bin(categorical(torch.softmax(logits, -1), u))
        return super().sample_sizes(st, sim, j, u)

    def privileged(self, st, sim):
        return torch.tanh(self.logit(st, sim))          # residual factors per type [B, nT]

    # ---- adversary score-function statistics
    def reset_score(self, sim):
        # per-simulator buffer (each sim's CUDA graph writes into its own static tensor)
        if getattr(sim, "S", None) is None:
            sim.S = torch.zeros(sim.B, self.d_psi(sim.K), sim.nT, device=sim.dev)
        else:
            sim.S.zero_()

    @torch.no_grad()
    def accum_score(self, st, sim, j, dt, valid, active):
        g = self.logit(st, sim)
        th = torch.tanh(g)
        lam = qr_base_rates(sim) * torch.exp(self.b * th) * self.scale
        c = self.b * (1 - th ** 2)
        w = -dt.unsqueeze(-1) * lam * c * active.float().unsqueeze(-1)
        w = w + onehot(j, sim.nT) * c * valid.float().unsqueeze(-1)
        psi = self.psi(st, sim)
        sim.S += psi.unsqueeze(-1) * w.unsqueeze(1)


# ============================================================================= Hawkes
N_GROUPS = 6   # L_bid, L_ask, C_bid, C_ask, M_bid, M_ask


def group_of(K: int) -> torch.Tensor:
    g = []
    for j in range(4 * K + 2):
        if j < 2 * K:
            g.append(j // K)
        elif j < 4 * K:
            g.append(2 + (j - 2 * K) // K)
        else:
            g.append(4 + (j - 4 * K))
    return torch.tensor(g, dtype=torch.long)


class HawkesModel(FlowModel):
    """QR-Hawkes: lambda_j(t) = lambda^QR_j(x_t) + mask_j * sum_g alpha[a,g,j] H_g(t)."""
    decaying = True

    def __init__(self, log_alpha: torch.Tensor, log_beta: torch.Tensor, K: int, scale: float = 1.0,
                 regime_mult: torch.Tensor | None = None):
        super().__init__()
        self.alpha = torch.exp(log_alpha)        # [A, 6, nT]
        self.beta = torch.exp(log_beta)          # [A]
        self.grp = group_of(K)
        self.scale = scale

    def init_state(self, sim):
        self.alpha, self.beta, self.grp = self.alpha.to(sim.dev), self.beta.to(sim.dev), self.grp.to(sim.dev)
        return {"H": torch.zeros(sim.B, N_GROUPS, device=sim.dev)}

    def _exc(self, st, sim, H):
        a = self.alpha[sim.asset]                                   # [B, 6, nT]
        return torch.einsum("bg,bgj->bj", H, a) * side_has_liquidity_mask(sim)

    def rates(self, st, sim):
        return (qr_base_rates(sim) + self._exc(st, sim, st["H"])) * self.scale

    def decay_rates(self, st, sim, dt):
        H = st["H"] * torch.exp(-self.beta[sim.asset] * dt).unsqueeze(-1)
        return (qr_base_rates(sim) + self._exc(st, sim, H)) * self.scale

    def observe(self, st, sim, j, v, dt, valid, agent=False):
        st["H"] = st["H"] * torch.exp(-self.beta[sim.asset] * dt).unsqueeze(-1)
        add = onehot(self.grp[j], N_GROUPS) * valid.float().unsqueeze(-1)
        st["H"] = st["H"] + add

    def privileged(self, st, sim):
        return torch.log1p(st["H"])


class SDHawkesModel(FlowModel):
    """State-dependent Hawkes. State s = imbalance bucket (3); baseline mu[a, s, nb, j] with target
    queue bucket nb (4); excitation alpha[a, s_src, g, j] depends on the state at the source event."""
    decaying = True

    def __init__(self, log_mu, log_alpha, log_beta, K):
        super().__init__()
        self.mu, self.alpha, self.beta = torch.exp(log_mu), torch.exp(log_alpha), torch.exp(log_beta)
        self.grp = group_of(K)

    _EDGES = {}

    @staticmethod
    def _edges(name, vals, dev):
        key = (name, str(dev))
        if key not in SDHawkesModel._EDGES:          # allocated once, outside any CUDA-graph capture
            SDHawkesModel._EDGES[key] = torch.tensor(vals, device=dev)
        return SDHawkesModel._EDGES[key]

    @staticmethod
    def imb_bucket(q, K):
        b1, a1 = q[:, 0], q[:, K]
        imb = (b1 - a1) / (b1 + a1).clamp_min(1.0)
        return torch.bucketize(imb, SDHawkesModel._edges("imb", [-0.33, 0.33], q.device))

    @staticmethod
    def qbucket(qv):
        return torch.bucketize(qv, SDHawkesModel._edges("q", [0.5, 5.5, 20.5], qv.device))

    def init_state(self, sim):
        for k in ("mu", "alpha", "beta", "grp"):
            setattr(self, k, getattr(self, k).to(sim.dev))
        self._edges("imb", [-0.33, 0.33], sim.dev)
        self._edges("q", [0.5, 5.5, 20.5], sim.dev)
        return {"H": torch.zeros(sim.B, 3 * N_GROUPS, device=sim.dev)}

    def _rates(self, sim, H):
        s = self.imb_bucket(sim.q, sim.K)
        nb = self.qbucket(sim.q[:, sim.qidx])                       # [B, nT]
        mu = self.mu[sim.asset, s]                                   # [B, 4, nT]
        mu = torch.gather(mu, 1, nb.unsqueeze(1)).squeeze(1)
        a = self.alpha[sim.asset].reshape(sim.B, 3 * N_GROUPS, sim.nT)
        return (mu + torch.einsum("bg,bgj->bj", H, a)) * side_has_liquidity_mask(sim)

    def rates(self, st, sim):
        return self._rates(sim, st["H"])

    def decay_rates(self, st, sim, dt):
        return self._rates(sim, st["H"] * torch.exp(-self.beta[sim.asset] * dt).unsqueeze(-1))

    def observe(self, st, sim, j, v, dt, valid, agent=False):
        st["H"] = st["H"] * torch.exp(-self.beta[sim.asset] * dt).unsqueeze(-1)
        s = self.imb_bucket(sim.q, sim.K)
        idx = s * N_GROUPS + self.grp[j]
        st["H"] = st["H"] + onehot(idx, 3 * N_GROUPS) * valid.float().unsqueeze(-1)


# ============================================================================= MDQR-lite
class MDQRNet(nn.Module):
    def __init__(self, nT, K, n_assets, hidden=64):
        super().__init__()
        self.enc = EventEncoder(nT, K, n_assets)
        d = self.enc.state_dim + nT + 1
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.rate = nn.Linear(hidden, nT)
        self.size = nn.Linear(hidden, 3 * 20)
        self.nT = nT

    def forward(self, q, last, asset):
        x = torch.cat([self.enc.state_input(q, asset), onehot(torch.where(last >= 0, last, torch.full_like(last, self.nT)), self.nT + 1)], -1)
        h = self.body(x)
        return self.rate(h), self.size(h)


class MDQRModel(FlowModel):
    def __init__(self, net: MDQRNet):
        super().__init__()
        self.net = net

    @torch.no_grad()
    def rates(self, st, sim):
        r, _ = self.net(sim.q, sim.last_type, sim.asset)
        return F.softplus(r) * side_has_liquidity_mask(sim)

    @torch.no_grad()
    def sample_sizes(self, st, sim, j, u):
        _, s = self.net(sim.q, sim.last_type, sim.asset)
        s = s.view(sim.B, 3, 20)[sim.ar, sim.kind_of[j]]
        return sim.size_from_bin(categorical(torch.softmax(s, -1), u))


# ============================================================================= KNN resampling
class KNNModel(FlowModel):
    """Next transition copied from a historical neighbour of the current state.

    Historical states are clustered (k-means, `centers` [A, C, d]); each cluster stores the
    indices of its members' next events (type, size, waiting time). Sampling picks the nearest
    centre and a uniformly random member (approximate K-NN with K = cluster size)."""
    def __init__(self, centers, member_ptr, members, next_j, next_v, next_dt):
        super().__init__()
        self.centers = centers            # [A, C, d]
        self.ptr = member_ptr             # [A, C+1] offsets into members
        self.members = members            # [A, M] padded
        self.nj, self.nv, self.ndt = next_j, next_v, next_dt   # [A, M]

    def init_state(self, sim):
        for k in ("centers", "ptr", "members", "nj", "nv", "ndt"):
            setattr(self, k, getattr(self, k).to(sim.dev))
        return {"v": torch.ones(sim.B, device=sim.dev)}

    @staticmethod
    def feats(q, last, kind_of):
        lk = torch.where(last >= 0, kind_of[last.clamp_min(0)], torch.full_like(last, 3)).float()
        return torch.cat([torch.log1p(q.clamp_min(0)), lk.unsqueeze(-1) * 0.5], -1)

    def sample_event(self, st, sim, t_left):
        x = self.feats(sim.q, sim.last_type, sim.kind_of)                     # [B, d]
        c = self.centers[sim.asset]                                           # [B, C, d]
        d2 = ((c - x.unsqueeze(1)) ** 2).sum(-1)
        k = d2.argmin(-1)
        lo = self.ptr[sim.asset, k]
        hi = self.ptr[sim.asset, k + 1]
        r = lo + (sim.rand() * (hi - lo).float()).long()
        r = torch.minimum(r, hi - 1)
        m = self.members[sim.asset, r]
        j = self.nj[sim.asset, m]
        st["v"] = self.nv[sim.asset, m].float()
        dt = self.ndt[sim.asset, m]
        return dt, j, dt < t_left

    def sample_sizes(self, st, sim, j, u):
        return st["v"]


# ============================================================================= agent-based market
class ABMModel(FlowModel):
    """Zero-intelligence background flow (Cont-Stoikov-Talreja style: constant arrivals,
    cancellations proportional to queue size) plus three strategic agent types:
      market maker with inventory I: quotes skewed by inventory, pulls liquidity when exposed,
        unwinds with market orders; holds share s_mm of the best queues;
      momentum traders: market orders in the direction of recent price changes;
      fundamental traders: market orders towards a latent random-walk value V."""
    def __init__(self, params: dict):
        super().__init__()
        self.p = params      # tensors [A, ...]

    def init_state(self, sim):
        for k, v in self.p.items():
            if isinstance(v, torch.Tensor):
                self.p[k] = v.to(sim.dev)
        z = torch.zeros(sim.B, device=sim.dev)
        return {"I": z.clone(), "mom": z.clone(), "V": z.clone(), "pprev": z.clone()}

    def rates(self, st, sim):
        p, K, a = self.p, sim.K, sim.asset
        q = sim.q
        lamL = p["lamL"][a]                         # [B, K]
        cC = p["cC"][a]                             # [B, K] per-unit cancel rate
        m0 = p["m0"][a]
        I = st["I"] / p["Iscale"][a]
        lam = torch.zeros(sim.B, sim.nT, device=sim.dev)
        mm = p["k_mm"][a]
        lam[:, 0:K] = lamL
        lam[:, K:2 * K] = lamL
        lam[:, 0] = lam[:, 0] + mm * torch.sigmoid(-2.0 * I)        # MM bids less when long
        lam[:, K] = lam[:, K] + mm * torch.sigmoid(2.0 * I)
        lam[:, 2 * K:3 * K] = cC * q[:, :K]
        lam[:, 3 * K:4 * K] = cC * q[:, K:]
        lam[:, 2 * K] = lam[:, 2 * K] + p["k_pull"][a] * torch.relu(I) * (q[:, 0] > 0).float()
        lam[:, 3 * K] = lam[:, 3 * K] + p["k_pull"][a] * torch.relu(-I) * (q[:, K] > 0).float()
        mom = st["mom"]
        gap = st["V"] - sim.pref
        lam[:, 4 * K] = m0 + p["u_mm"][a] * torch.relu(I) + p["k_mom"][a] * torch.relu(-mom) \
            + p["k_f"][a] * torch.relu(-gap)
        lam[:, 4 * K + 1] = m0 + p["u_mm"][a] * torch.relu(-I) + p["k_mom"][a] * torch.relu(mom) \
            + p["k_f"][a] * torch.relu(gap)
        return lam * side_has_liquidity_mask(sim)

    def observe(self, st, sim, j, v, dt, valid, agent=False):
        p, K, a = self.p, sim.K, sim.asset
        isMb = valid & (j == 4 * K)
        isMa = valid & (j == 4 * K + 1)
        s = p["s_mm"][a]
        st["I"] = st["I"] + torch.where(isMb, s * v, torch.zeros_like(v)) - torch.where(isMa, s * v, torch.zeros_like(v))
        # momentum signal: EMA of reference-price changes; fundamental value random walk
        dp = sim.pref - st["pprev"]
        st["mom"] = st["mom"] * torch.exp(-dt / 30.0) + dp
        st["pprev"] = sim.pref.clone()
        st["V"] = st["V"] + p["sig_V"][a] * torch.sqrt(dt.clamp_min(0)) * sim.randn()
        st["I"] = st["I"] * torch.exp(-dt / 600.0)

    def privileged(self, st, sim):
        return torch.stack([st["I"] / 50, st["mom"], (st["V"] - sim.pref) / 5], -1)


# ============================================================================= regimes (E7)
class RegimeModel(HawkesModel):
    """Markov-modulated QR-Hawkes: regime z multiplies the QR part of L, C, M intensities.
    Regime switches compete with order events (rate G[z, z']). Exposes z (privileged) and an
    exact forward filter belief (A2 oracle) updated on every background event."""
    decaying = True

    def __init__(self, log_alpha, log_beta, K, mult: torch.Tensor, G: torch.Tensor):
        super().__init__(log_alpha, log_beta, K)
        self.mult = mult          # [R, 3] multipliers for kinds L, C, M
        self.G = G                # [R, R] generator (rows sum to 0)
        self.R = mult.shape[0]

    def init_state(self, sim):
        st = super().init_state(sim)
        self.mult, self.G = self.mult.to(sim.dev), self.G.to(sim.dev)
        pi0 = torch.full((self.R,), 1.0 / self.R, device=sim.dev)
        st["z"] = categorical(pi0.expand(sim.B, -1), sim.rand())
        st["belief"] = pi0.expand(sim.B, -1).clone()
        st["switches"] = torch.zeros(sim.B, device=sim.dev)
        st["t_switch"] = torch.full((sim.B,), -1.0, device=sim.dev)
        return st

    def _qr_by_regime(self, sim):
        base = qr_base_rates(sim)                                       # [B, nT]
        km = self.mult[:, sim.kind_of]                                  # [R, nT]
        return base.unsqueeze(1) * km.unsqueeze(0)                      # [B, R, nT]

    def rates(self, st, sim):
        lamR = self._qr_by_regime(sim)[sim.ar, st["z"]]
        return lamR + self._exc(st, sim, st["H"])

    def decay_rates(self, st, sim, dt):
        lamR = self._qr_by_regime(sim)[sim.ar, st["z"]]
        H = st["H"] * torch.exp(-self.beta[sim.asset] * dt).unsqueeze(-1)
        return lamR + self._exc(st, sim, H)

    def sample_event(self, st, sim, t_left):
        dt, j, valid = super().sample_event(st, sim, t_left)
        # competing regime switch
        out = -self.G[st["z"], st["z"]]
        dts = -torch.log(sim.rand().clamp_min(1e-12)) / out.clamp_min(1e-9)
        sw = (dts < dt) & (dts < t_left)
        self._switch = sw
        dt = torch.where(sw, dts, dt)
        valid = valid & ~sw
        # cache pre-event quantities for the exact filter (observe() sees the post-event book)
        lamR = self._qr_by_regime(sim)
        exc = self._exc(st, sim, st["H"] * torch.exp(-self.beta[sim.asset] * torch.minimum(dt, t_left)).unsqueeze(-1))
        self._pending = (lamR, exc)
        return dt, j, valid

    def observe(self, st, sim, j, v, dt, valid, agent=False):
        if not agent:
            pend = getattr(self, "_pending", None)
            if pend is None:
                lamR = self._qr_by_regime(sim)
                exc = self._exc(st, sim, st["H"])
            else:
                lamR, exc = pend
            self._filter(st, sim, j, dt, valid, lamR, exc)
            self._pending = None
        super().observe(st, sim, j, v, dt, valid, agent)
        sw = getattr(self, "_switch", None)
        if sw is not None and not agent:
            P = self.G.clamp_min(0)
            P = P / P.sum(-1, keepdim=True)
            znew = categorical(P[st["z"]], sim.rand())
            st["z"] = torch.where(sw, znew, st["z"])
            st["switches"] += sw.float()
            st["t_switch"] = torch.where(sw, sim.t + dt, st["t_switch"])
            self._switch = None

    def _filter(self, st, sim, j, dt, valid, lamR, exc):
        """Exact forward filter: b <- b expm((G - diag(Lambda_r)) dt), then x lambda_{j,r}.
        (The Hawkes part of the compensator is regime-independent and cancels.)
        Numerics (follow-up FU1): Lambda dt reaches ~4e3, so exp(-Lambda dt) underflowed for every
        regime and the belief became all zeros on ~25 % of decisions. The common factor
        exp(-min_r Lambda_r dt) cancels in the normalisation, so it is factored out (exact); the
        likelihoods are rescaled by their maximum for the same reason."""
        Lam = lamR.sum(-1)                                              # [B, R]
        Lam = Lam - Lam.amin(-1, keepdim=True)
        M = self.G.unsqueeze(0) - torch.diag_embed(Lam)                 # [B, R, R]
        E = expm_small(M * dt.view(-1, 1, 1))
        b = torch.einsum("br,brs->bs", st["belief"], E)
        lik = lamR[sim.ar, :, j] + exc[sim.ar, j].unsqueeze(-1)          # [B, R]
        lik = lik / lik.amax(-1, keepdim=True).clamp_min(1e-30)
        b = torch.where(valid.unsqueeze(-1), b * lik, b)
        s = b.sum(-1, keepdim=True)
        st["belief"] = torch.where(s > 1e-30, b / s.clamp_min(1e-30), st["belief"])

    def privileged(self, st, sim):
        return onehot(st["z"], self.R)
