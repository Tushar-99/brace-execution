"""Policy, critic, behaviour prior and belief encoders (PDF 4.1, 5A module table).

Actor logits = l0(h) + b_pi * tanh(Delta_theta(h, beta, kappa, c, nu))      ('residual' mode)
             = Delta_theta(...)                                            ('scratch' mode)
             = l0(h) + Delta_theta(...), KL(pi || pi0) penalised in the loss ('kl' mode, AB-P3)
Belief:  'switching' = neural HMM filter with an explicit learned Markov transition prior over a
         discrete regime, trained by the exact marginal likelihood (forward algorithm) of epoch
         activity features (tight ELBO for a discrete latent);
         'varibad'   = GRU -> Gaussian latent, ELBO with a decoder of the next activity features
                       and a fixed N(0, I) prior (assumes one task per episode, Zintgraf et al.);
         'oracle'    = exact filter from the ground-truth simulator (A2), supplied by the env;
         'none'.
Critic: V(h, s_priv) uses the observation history AND the privileged simulator state
        (unbiased asymmetric form, Baisero & Amato 2022); 'state' = privileged only (AB-P5);
        'symmetric' = history only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ACT_FEATS = [4, 5, 6, 8, 16, 7]       # obs indices: signed flow, volume, events, dpref, MO rate, fillfrac


class GRUEnc(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)

    def forward(self, x, h0=None):
        y, h = self.gru(self.inp(x), h0)
        return y, h


class PriorNet(nn.Module):
    """Behaviour prior l0: GRU over observations -> action logits (frozen after AWR fit)."""
    def __init__(self, d_obs, n_actions, hidden=64):
        super().__init__()
        self.enc = GRUEnc(d_obs, hidden)
        self.head = nn.Linear(hidden, n_actions)
        self.floor = 0.02

    def forward(self, obs, h0=None):
        y, h = self.enc(obs, h0)
        p = torch.softmax(self.head(y), -1)
        p = (1 - self.floor) * p + self.floor / p.shape[-1]          # uniform floor
        return torch.log(p), h


class SwitchingBelief(nn.Module):
    def __init__(self, R=3, d=len(ACT_FEATS)):
        super().__init__()
        self.R = R
        self.logit_T = nn.Parameter(torch.eye(R) * 3.0)
        self.mu = nn.Parameter(torch.randn(R, d) * 0.5)
        self.logvar = nn.Parameter(torch.zeros(R, d))
        self.prior = nn.Parameter(torch.zeros(R))

    def forward(self, e):
        """e [B, N, d] activity features observed at decision k (about epoch k-1).
        Returns filtered beliefs [B, N, R] and the marginal log-likelihood per sequence."""
        B, N, d = e.shape
        T = torch.softmax(self.logit_T, -1)
        logp = F.log_softmax(self.prior, -1).expand(B, -1)
        out, ll = [], torch.zeros(B, device=e.device)
        var = self.logvar.exp()
        for k in range(N):
            if k > 0:
                logp = torch.logsumexp(logp.unsqueeze(-1) + torch.log(T + 1e-8).unsqueeze(0), 1)
                x = e[:, k].unsqueeze(1)                                 # [B, 1, d]
                lik = -0.5 * (((x - self.mu) ** 2) / var + self.logvar + math.log(2 * math.pi)).sum(-1)
                joint = logp + lik
                c = torch.logsumexp(joint, -1)
                ll = ll + c
                logp = joint - c.unsqueeze(-1)
            out.append(logp.exp())
        return torch.stack(out, 1), ll


class VariBADBelief(nn.Module):
    def __init__(self, d=len(ACT_FEATS), z=4, hidden=32):
        super().__init__()
        self.enc = GRUEnc(d, hidden)
        self.mu = nn.Linear(hidden, z)
        self.lv = nn.Linear(hidden, z)
        self.dec = nn.Sequential(nn.Linear(z, hidden), nn.Tanh(), nn.Linear(hidden, d))
        self.R = 2 * z

    def forward(self, e):
        y, _ = self.enc(e)
        mu, lv = self.mu(y), self.lv(y).clamp(-6, 3)
        zs = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        # predict the NEXT epoch's activity features (task inference); last step has no target
        pred = self.dec(zs[:, :-1])
        rec = -((pred - e[:, 1:]) ** 2).sum(-1)
        kl = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(-1)
        elbo = rec.sum(1) - kl.sum(1)
        return torch.cat([mu, lv], -1), elbo


class ActorCritic(nn.Module):
    def __init__(self, d_obs, d_priv, n_actions, hidden=64, mode="residual", b_pi=2.0, belief="none",
                 R=3, critic="history_state", prior: PriorNet | None = None, memoryless: bool = False,
                 no_deep: bool = False):
        super().__init__()
        self.mode, self.b_pi, self.belief_kind, self.critic_kind = mode, b_pi, belief, critic
        self.memoryless = memoryless
        # AB-A2: optional action mask removing limit orders deeper than level 1
        m = torch.zeros(n_actions)
        if no_deep:
            for a in range(1, n_actions):
                if (a - 1) % 4 >= 2:
                    m[a] = -1e9
        self.register_buffer("amask", m)
        self.n_actions = n_actions
        self.prior = prior
        if prior is not None:
            for p in self.prior.parameters():
                p.requires_grad_(False)
        if belief == "switching":
            self.belief = SwitchingBelief(R)
            d_b = R
        elif belief == "varibad":
            self.belief = VariBADBelief()
            d_b = self.belief.R
        elif belief == "oracle":
            self.belief = None
            d_b = R
        else:
            self.belief = None
            d_b = 0
        self.d_b = d_b
        self.actor = GRUEnc(d_obs + d_b, hidden)
        self.pi_head = nn.Linear(hidden, n_actions)
        nn.init.zeros_(self.pi_head.weight)
        nn.init.zeros_(self.pi_head.bias)
        if critic != "state":
            self.critic_enc = GRUEnc(d_obs + d_b, hidden)
        d_c = (hidden if critic != "state" else 0) + (d_priv if critic != "symmetric" else 0) + \
              (d_obs if critic == "state" else 0)
        self.v_head = nn.Sequential(nn.Linear(d_c, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    # ---------------------------------------------------------- full-sequence evaluation
    def forward(self, obs, priv, oracle_belief=None):
        """obs [B, N, d], priv [B, N, p] -> logits [B, N, A], values [B, N], aux (belief) loss."""
        aux = torch.zeros((), device=obs.device)
        b = None
        if self.belief_kind in ("switching", "varibad"):
            e = obs[..., ACT_FEATS]
            b, ll = self.belief(e)
            aux = -ll.mean() / obs.shape[1]
        elif self.belief_kind == "oracle":
            b = oracle_belief
        x = torch.cat([obs, b.detach() if b is not None else obs[..., :0]], -1)
        if self.memoryless:                      # E7 baseline: no recurrence (current observation only)
            Bn, Nn, D = x.shape
            y, _ = self.actor(x.reshape(Bn * Nn, 1, D))
            y = y.reshape(Bn, Nn, -1)
        else:
            y, _ = self.actor(x)
        delta = self.pi_head(y)
        if self.mode == "residual" and self.prior is not None:
            l0, _ = self.prior(obs)
            logits = l0 + self.b_pi * torch.tanh(delta)
        elif self.mode == "kl" and self.prior is not None:
            l0, _ = self.prior(obs)
            logits = l0 + delta
        else:
            l0 = None
            logits = delta
        logits = logits + self.amask
        if self.critic_kind == "state":
            cin = torch.cat([obs, priv], -1)
        else:
            yc, _ = self.critic_enc(x)
            cin = yc if self.critic_kind == "symmetric" else torch.cat([yc, priv], -1)
        v = self.v_head(cin).squeeze(-1)
        return logits, v, aux, l0, b

    @torch.no_grad()
    def act(self, obs_seq, priv_seq, oracle_seq=None, greedy=False):
        """Act on the last step of a growing sequence (N <= 20, so re-encoding is cheap)."""
        logits, v, _, _, b = self.forward(obs_seq, priv_seq, oracle_seq)
        lg = logits[:, -1]
        if greedy:
            a = lg.argmax(-1)
        else:
            a = torch.multinomial(torch.softmax(lg, -1), 1).squeeze(-1)
        lp = torch.log_softmax(lg, -1).gather(1, a.unsqueeze(1)).squeeze(1)
        return a, lp, v[:, -1], b[:, -1] if b is not None else None


class QNet(nn.Module):
    """Double-DQN Q network on (time, inventory, price, depth) features (Espana et al. 2025)."""
    def __init__(self, d_in, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)
