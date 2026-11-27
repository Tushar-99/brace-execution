"""Constrained adversarial order-flow model (central contribution C1; PDF 4.3, 5A step 7, 7.3.3).

g_phi = g_hat + psi(x, h) @ Phi  inside  lambda = lambda^QR * exp(b tanh(g_phi)),
so ||b tanh g||_inf <= b holds by construction. The adversary ascends

  J_adv(Phi) = CVaR_alpha^{pi, g_phi}(IS)
              - mu_l  [ l_val(g_hat) - eps - l_val(g_phi) ]_+          (fits held-out data)
              - mu_I  sum_phi' dist(I_g(phi'), [I_lo, I_hi])            (impact band)
              - mu_RT [ -RT_g ]_+                                       (no round-trip arbitrage)

Gradients: the policy-cost and probe terms by the score-function estimator through the event
log-likelihood (sufficient statistics accumulated online in the simulator), the likelihood term by
autograd on cached validation features. Variants: 'revised' (all constraints), 'likelihood'
(original BRACE), 'knowledge' (impact + round trip), 'rambo' (soft likelihood regulariser, no
slack), 'none' (bound b only).
"""
from __future__ import annotations

import numpy as np
import torch

from brace.eval.impact import impact_probe, roundtrip_probe, band_bounds
from brace.policy.cvar import cvar, var
from brace.sim.models import book_features, qr_base_rates
from brace.calib.seqdata import fake_sim

VARIANTS = {"revised": ("likelihood", "impact", "roundtrip"), "likelihood": ("likelihood",),
            "knowledge": ("impact", "roundtrip"), "rambo": ("rambo",), "none": ()}


@torch.no_grad()
def build_val_cache(model, tab, seqs: list, asset_ids: list, K: int, dev="cuda", max_events=40000):
    """Run the fitted residual GRU over validation events; cache what the LL of g_phi needs."""
    net = model.net
    cache = {"psi": [], "g": [], "base": [], "j": [], "dt": [], "asset": []}
    for s, a in zip(seqs, asset_ids):
        n = min(s["n"], max_events)
        q = torch.as_tensor(s["qpre"][:n], device=dev)
        qp = torch.as_tensor(s["qpost"][:n], device=dev)
        j = torch.as_tensor(s["j"][:n], device=dev)
        v = torch.as_tensor(s["v"][:n], device=dev)
        dt = torch.as_tensor(s["dt"][:n], device=dev)
        asset = torch.full((n,), a, device=dev, dtype=torch.long)
        # anonymous trade-flow features exactly as the simulator computes them
        flow = np.zeros(n, dtype=np.float32)
        tsl = np.zeros(n, dtype=np.float32)
        f, ts = 0.0, 0.0
        jj, vv, dd = s["j"][:n], s["v"][:n], s["dt"][:n]
        for i in range(n):
            ts += dd[i]
            flow[i], tsl[i] = f, ts                                  # pre-event values
            if jj[i] >= 4 * K:
                sg = 1.0 if jj[i] == 4 * K + 1 else -1.0
                f = 0.9 * f + 0.1 * sg * vv[i]
                ts = 0.0
        H = _run_gru(net, j, v, dt, qp, asset)
        g = net.g(H, q, asset)
        psi = torch.cat([H, book_features(q, K), torch.as_tensor(flow, device=dev).unsqueeze(-1) / 5,
                         torch.log1p(torch.as_tensor(tsl, device=dev)).unsqueeze(-1) / 3,
                         torch.ones(n, 1, device=dev)], -1)
        base = qr_base_rates(fake_sim(tab, q, asset, K), q)
        for k, val in (("psi", psi), ("g", g), ("base", base), ("j", j), ("dt", dt), ("asset", asset)):
            cache[k].append(val)
    return {k: torch.cat(v) for k, v in cache.items()}


@torch.no_grad()
def _run_gru(net, j, v, dt, qp, asset, chunk=4096):
    """Hidden state h_{n-1} before each event, computed in parallel chunks (warm-up 256 events)."""
    n = len(j)
    H = torch.zeros(n, net.hidden, device=j.device)
    starts = list(range(0, n, chunk))
    warm = 256
    S = len(starts)
    L = chunk + warm
    idx = torch.full((S, L), -1, dtype=torch.long, device=j.device)
    for s_i, st in enumerate(starts):
        lo = max(0, st - warm)
        seg = torch.arange(lo, min(n, st + chunk), device=j.device)
        idx[s_i, :len(seg)] = seg
    h = torch.zeros(S, net.hidden, device=j.device)
    for t in range(L):
        ix = idx[:, t]
        ok = ix >= 0
        ixc = ix.clamp_min(0)
        if bool(ok.any()):          # later (warm) writes overwrite cold warm-up states
            H.index_copy_(0, ixc[ok], h[ok])
        x = net.enc.event_input(j[ixc], v[ixc], dt[ixc], qp[ixc], asset[ixc])
        h = torch.where(ok.unsqueeze(-1), net.cell(x, h), h)
    return H


def val_ll(cache, Phi, b, n_assets):
    g = cache["g"] + cache["psi"] @ Phi
    lam = cache["base"] * torch.exp(b * torch.tanh(g))
    ll = torch.log(lam.gather(1, cache["j"].unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - lam.sum(-1) * cache["dt"]
    out = torch.zeros(n_assets, device=ll.device).index_add(0, cache["asset"], ll)
    cnt = torch.bincount(cache["asset"], minlength=n_assets).clamp_min(1)
    return out / cnt


class Adversary:
    def __init__(self, model, tab, cfg, val_cache, eps: torch.Tensor, base_ll: torch.Tensor,
                 score_env, probe_env, rt_env, variant="revised", eps_mult=None, target=None, alpha=0.95):
        ac = cfg["adversary"]
        self.model, self.tab, self.cfg = model, tab, cfg
        self.cache, self.eps, self.base_ll = val_cache, eps, base_ll
        self.score_env, self.probe_env, self.rt_env = score_env, probe_env, rt_env
        self.variant = variant
        self.cons = VARIANTS[variant]
        self.eps_mult = ac["eps_mult"] if eps_mult is None else eps_mult
        self.target = target or ac["target"]
        self.alpha = alpha
        self.every = ac["every"]
        self.mu_l, self.mu_I, self.mu_rt = ac["mu_l"], ac["mu_I"], ac["mu_rt"]
        self.phis = ac["probe_phis"]
        self.band = cfg["impact_band"]
        dev = score_env.dev
        d, nT = model.d_psi(tab.K), 4 * tab.K + 2
        self.Phi = torch.zeros(d, nT, device=dev)
        model.Phi = self.Phi                     # shared tensor; updated in place (CUDA-graph safe)
        self.m = torch.zeros_like(self.Phi)
        self.v = torch.zeros_like(self.Phi)
        self.lr = ac["lr"]
        self.t = 0
        self.last_stats = {}
        self.n_assets = len(tab.names)

    # ------------------------------------------------------------------ pieces
    def _policy_grad(self, policy):
        env = self.score_env
        smp = getattr(policy, "sampler", None)
        T, q, k = smp.sample(env.B, env.dev) if smp is not None else (None, None, None)
        if T is not None:
            env.T, env.q_frac, env.kappa = T, q, k
        obs = env.reset()
        pol = policy.eval_policy() if hasattr(policy, "eval_policy") else policy
        pol.reset(env)
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        C = env.cost_hs
        S = env.sim.S
        if self.target == "cvar":
            vv = torch.quantile(C, self.alpha)
            f = (C - vv).clamp_min(0) / (1 - self.alpha)
            f = f - f.mean()                     # baseline (control variate)
            J = float(cvar(C.cpu().numpy(), self.alpha))
        else:
            f = C - C.mean()
            J = float(C.mean())
        return torch.einsum("b,bdj->dj", f, S) / env.B, J

    def _impact_grad(self):
        env = self.probe_env
        I, ph, _ = impact_probe(env, self.phis, T_sec=600.0)
        S = env.sim.S
        lo, hi = band_bounds(np.array(self.phis), self.band)
        G = torch.zeros_like(self.Phi)
        pen, means = 0.0, {}
        for i, p in enumerate(self.phis):
            m = ph == p
            Im = I[m].mean()
            means[p] = float(Im)
            if Im > hi[i]:
                sgn, pen = 1.0, pen + float(Im - hi[i])
            elif Im < lo[i]:
                sgn, pen = -1.0, pen + float(lo[i] - Im)
            else:
                continue
            gI = torch.einsum("b,bdj->dj", (I[m] - Im), S[m]) / m.sum()
            G = G + sgn * gI
        return G, pen, means

    def _rt_grad(self):
        env = self.rt_env
        RT = roundtrip_probe(env)
        S = env.sim.S
        m = RT.mean()
        if m >= 0:
            return torch.zeros_like(self.Phi), 0.0, float(m)
        gRT = torch.einsum("b,bdj->dj", RT - m, S) / env.B
        return -gRT, float(-m), float(m)          # gradient of [-RT]_+ = -grad RT

    def _ll_grad(self, soft=False):
        Phi = self.Phi.clone().requires_grad_(True)
        ll = val_ll(self.cache, Phi, self.model.b, self.n_assets)
        if soft:
            pen = (self.base_ll - ll).sum()
        else:
            pen = torch.relu(self.base_ll - self.eps * self.eps_mult - ll).sum()
        pen.backward()
        return Phi.grad.detach(), float(pen), (self.base_ll - ll).detach().cpu().numpy()

    # ------------------------------------------------------------------ update
    def update(self, policy, it=None):
        G_cost, J = self._policy_grad(policy)
        G = G_cost.clone()
        stats = {"adv_J": J}
        if "likelihood" in self.cons or "rambo" in self.cons:
            gl, pl, drop = self._ll_grad(soft="rambo" in self.cons)
            G = G - self.mu_l * gl
            stats.update({"adv_ll_pen": pl, "adv_ll_drop": float(np.mean(drop))})
        else:
            _, _, drop = self._ll_grad()
            stats["adv_ll_drop"] = float(np.mean(drop))
        if "impact" in self.cons:
            gi, pi, means = self._impact_grad()
            G = G - self.mu_I * gi
            stats["adv_I_pen"] = pi
        if "roundtrip" in self.cons:
            gr, pr, rt = self._rt_grad()
            G = G - self.mu_rt * gr
            stats.update({"adv_rt_pen": pr, "adv_rt": rt})
        # Adam ascent on J_adv
        self.t += 1
        b1, b2 = 0.9, 0.999
        self.m.mul_(b1).add_((1 - b1) * G)
        self.v.mul_(b2).add_((1 - b2) * G * G)
        mh = self.m / (1 - b1 ** self.t)
        vh = self.v / (1 - b2 ** self.t)
        self.Phi.add_(self.lr * mh / (vh.sqrt() + 1e-8))
        stats["adv_phi_norm"] = float(self.Phi.norm())
        self.last_stats = stats
        return stats

    def state_dict(self):
        return {"Phi": self.Phi.cpu(), "m": self.m.cpu(), "v": self.v.cpu(), "t": self.t}

    def load_state_dict(self, d):
        self.Phi.copy_(d["Phi"])
        self.m.copy_(d["m"])
        self.v.copy_(d["v"])
        self.t = d["t"]
