"""Evolution strategies for the bounded residual on the behaviour prior (second follow-up).

Policy (same form as the BRACE stack, PDF 4.1):   logits = l0(h) + b_pi * tanh(W [g, o, 1])
  l0, g   log-probabilities and GRU state of the frozen behaviour prior (history-dependent)
  o       current observation (includes time left, inventory, accrued cost, kappa, nu)
  W       the only trained parameters (n_actions x (hidden + d_obs + 1)); W = 0 is the prior
  With kappa interaction, W = W0 + kt W1, kt = (kappa - mid) / half-range in [-1, 1]: the residual may differ
  between tight and loose risk budgets (twice the parameters).
Actions are greedy in training and at test, so the trained and the evaluated policy are the same.

Search: OpenAI-ES (Salimans et al. 2017) with antithetic pairs, centred-rank shaping and Adam. The whole
population is rolled out in one simulator batch; every member gets the same episode draws (horizon,
size, kappa, asset). Fitness of a member (minimised):
    mean cost + rho * mean_b max(0, CVaR_alpha(C | kappa-bin b) - mean kappa of bin b)
so the risk budget is part of the objective itself; there is no critic and no dual variable.
With bin_ranks, members are ranked inside every kappa bin separately (mean cost in the bin + rho * that bin's
violation) and the ranks are averaged: every budget level then carries the same weight, so a budget that cannot
be met does not drown the cost signal of the budgets that can.
nu (an observation input) is the pooled per-bin VaR, tracked as in the PPO trainer.

Hybrid (PPO then ES): the base can be a trained PPO actor instead of the prior (PPOBase). PPO learns the
low-cost policy by gradient; ES then searches a bounded correction on top of it with the risk budget in the score:
    logits = logits_PPO(h) + b_es * tanh(W [y_PPO, o, 1]),      W = 0 is the PPO policy itself.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from brace.policy.cvar import KappaDual, cvar
from brace.utils.common import get_logger

log = get_logger("es")


class PriorBase:
    """Base policy = frozen behaviour prior; one GRU step per decision."""
    def __init__(self, prior):
        self.prior = prior
        self.hidden = prior.enc.gru.hidden_size

    def reset(self, env):
        self.h = None

    @torch.no_grad()
    def step(self, env, obs):
        y, self.h = self.prior.enc(obs.unsqueeze(1), self.h)
        g = y[:, 0]
        p = torch.softmax(self.prior.head(g), -1)
        return torch.log((1 - self.prior.floor) * p + self.prior.floor / p.shape[-1]), g


class PPOBase:
    """Base policy = frozen actor of a trained PPO policy (ActorCritic); the sequence is re-encoded each step."""
    def __init__(self, ac):
        self.ac = ac
        self.hidden = ac.pi_head.in_features
        assert ac.belief_kind in ("none", "switching", "varibad"), "oracle belief is not supported as an ES base"

    def reset(self, env):
        self.obs = []

    @torch.no_grad()
    def step(self, env, obs):
        from brace.policy.networks import ACT_FEATS
        ac = self.ac
        self.obs.append(obs)
        O = torch.stack(self.obs, 1)
        b = ac.belief(O[..., ACT_FEATS])[0] if ac.belief_kind in ("switching", "varibad") else None
        x = torch.cat([O, b if b is not None else O[..., :0]], -1)
        if ac.memoryless:
            y = ac.actor(x[:, -1:])[0][:, -1]
        else:
            y = ac.actor(x)[0][:, -1]
        delta = ac.pi_head(y)
        if ac.prior is not None and ac.mode in ("residual", "kl"):
            l0 = ac.prior(O)[0][:, -1]
            lg = l0 + (ac.b_pi * torch.tanh(delta) if ac.mode == "residual" else delta)
        else:
            lg = delta
        return lg + ac.amask, y


class DQNBase:
    """Base policy = frozen double-DQN Q network over the full action set (stage B, configs/n25_search.yaml):
    preferences = Q-values standardised across actions in each state (mean 0, standard deviation 1), so the bounded
    correction acts on a scale comparable to PPO logits; features = the Q network's last hidden layer. The greedy
    action at theta = 0 is the DQN's own greedy action."""
    def __init__(self, dqn_policy):
        self.q = dqn_policy.q
        self.actions = dqn_policy.actions
        self.hidden = self.q.net[-1].in_features

    def reset(self, env):
        assert len(self.actions) == env.n_actions and bool((self.actions.cpu() == torch.arange(env.n_actions)).all()), \
            "the DQN base must use the full action set (placement=True)"

    @torch.no_grad()
    def step(self, env, obs):
        from brace.baselines.learned import dqn_features
        h = self.q.net[:-1](dqn_features(env, obs))
        qv = self.q.net[-1](h)
        return (qv - qv.mean(-1, keepdim=True)) / (qv.std(-1, keepdim=True) + 1e-6), h


class ACBase:
    """Base policy = a fixed schedule (stage D, configs/n25_search.yaml: the calibrated Almgren-Chriss schedule):
    preference 1.0 for the schedule's action and 0 for every other action, so theta = 0 is the schedule itself;
    features = the schedule's state (remaining inventory / Q, the schedule's target after this step / Q, elapsed steps / N,
    the schedule's child order in TWAP slices)."""
    def __init__(self, sched):
        assert sched.kind == "ac", "the schedule base expects an Almgren-Chriss schedule"
        self.s = sched
        self.hidden = 4

    def reset(self, env):
        self.s.reset(env)

    @torch.no_grad()
    def step(self, env, obs):
        a = self.s.act(env, obs).long()
        l0 = torch.zeros(env.B, env.n_actions, device=env.dev)
        l0.scatter_(1, a.unsqueeze(1), 1.0)
        k, Q = env.k, env.Q
        child = self.s.target_child(env)
        g = torch.stack([env.sim.ag_inv.clamp_min(0) / Q, self.s.x[:, k + 1], torch.full_like(Q, k / env.N),
                         child / (Q / env.N)], -1)
        return l0, g


class ESResidualPolicy:
    """theta [D] (one policy) or [P, D] (a population; env i uses member i // (B // P))."""
    def __init__(self, prior, theta: torch.Tensor, b_pi: float, n_actions: int, dual: KappaDual | None = None,
                 greedy: bool = True, kscale: tuple | None = None):
        self.base = prior if hasattr(prior, "step") else PriorBase(prior)
        self.b_pi, self.A, self.dual, self.greedy = b_pi, n_actions, dual, greedy
        self.kscale = kscale                      # (mid, half-range) of kappa, or None: no kappa interaction
        self.theta = theta if theta.dim() == 2 else theta.unsqueeze(0)

    @staticmethod
    def n_params(d_obs, hidden, n_actions, kappa_interact=False):
        return n_actions * (hidden + d_obs + 1) * (2 if kappa_interact else 1)

    def reset(self, env):
        P = self.theta.shape[0]
        assert env.B % P == 0, "batch must be a multiple of the population"
        self.W = self.theta.to(env.dev).view(P, self.A, -1)
        self.member = torch.arange(env.B, device=env.dev) // (env.B // P)
        self.base.reset(env)
        if self.dual is not None:
            env.nu = torch.as_tensor(self.dual.nu_of(env.kappa.cpu().numpy()), device=env.dev, dtype=torch.float)

    @torch.no_grad()
    def act(self, env, obs):
        lg = self.logits(env, obs)
        return lg.argmax(-1) if self.greedy else torch.multinomial(torch.softmax(lg, -1), 1).squeeze(-1)

    @torch.no_grad()
    def logits(self, env, obs):
        l0, g = self.base.step(env, obs)
        x = torch.cat([g, obs, torch.ones_like(obs[:, :1])], -1)
        if self.kscale is not None:
            kt = ((env.kappa - self.kscale[0]) / self.kscale[1]).clamp(-1.5, 1.5).unsqueeze(-1)
            x = torch.cat([x, kt * x], -1)
        if self.W.shape[0] == 1:
            delta = x @ self.W[0].T
        else:
            delta = torch.einsum("bad,bd->ba", self.W[self.member], x)
        return l0 + self.b_pi * torch.tanh(delta)


@torch.no_grad()
def score_policy(env, pol, horizons, q_lo, q_hi, k_lo, k_hi, alpha, rho=10.0, n_bins=4, seed=99):
    """Greedy policy on fixed episodes (every horizon, sizes log-uniform, kappa uniform): mean cost, CVaR and the
    training objective mean + rho * mean violation over kappa bins. Used to select among snapshots on the
    validation-period simulator."""
    import math
    B, dev = env.B, env.dev
    edges = np.linspace(k_lo, k_hi, n_bins + 1)
    Cs, Ks = [], []
    for j, h in enumerate(horizons):
        env.sim._n_resets = j - 1
        g = torch.Generator().manual_seed(seed)
        env.T = torch.full((B,), float(h), device=dev)
        env.q_frac = torch.exp(torch.empty(B).uniform_(math.log(q_lo), math.log(q_hi), generator=g)).to(dev)
        env.kappa = torch.empty(B).uniform_(k_lo, k_hi, generator=g).to(dev)
        env.reset()
        pol.reset(env)
        obs = env.obs()
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        Cs.append(env.cost_hs.cpu().numpy())
        Ks.append(env.kappa.cpu().numpy())
    C, Kp = np.concatenate(Cs), np.concatenate(Ks)
    b = np.clip(np.digitize(Kp, edges) - 1, 0, n_bins - 1)
    cv = [cvar(C[b == i], alpha) for i in range(n_bins)]
    viol = [max(0.0, cv[i] - Kp[b == i].mean()) for i in range(n_bins)]
    return {"mean_hs": float(C.mean()), "cvar_hs": cvar(C, alpha), "cvar_by_bin": [float(x) for x in cv],
            "viol_mean": float(np.mean(viol)), "bins_ok": int(sum(v == 0 for v in viol)),
            "fitness": float(C.mean() + rho * np.mean(viol))}


def centred_ranks(f: np.ndarray) -> np.ndarray:
    r = np.empty(len(f))
    r[np.argsort(f)] = np.arange(len(f))
    return r / (len(f) - 1) - 0.5


def train_es(env, prior, sampler, alpha: float, k_lo: float, k_hi: float, b_pi: float = 2.0, pop: int = 32,
             sigma: float = 0.05, lr: float = 0.02, rho: float = 10.0, n_bins: int = 4, seed: int = 0,
             max_seconds: float | None = None, max_gens: int | None = None, history: list | None = None,
             max_episodes: int | None = None, snapshots: dict | None = None, snap_episodes: int | None = None,
             kappa_interact: bool = False, bin_ranks: bool = False):
    """Returns (theta [D] on CPU, KappaDual holding nu). Stops at max_gens, max_episodes or max_seconds."""
    assert pop % 2 == 0 and env.B % pop == 0
    dev, B, per = env.dev, env.B, env.B // pop
    A = env.n_actions
    base = prior if hasattr(prior, "step") else PriorBase(prior)
    D = ESResidualPolicy.n_params(env.OBS_DIM, base.hidden, A, kappa_interact)
    kscale = (0.5 * (k_lo + k_hi), 0.5 * (k_hi - k_lo)) if kappa_interact else None
    gen = torch.Generator().manual_seed(seed * 7919 + 13)       # own stream: the simulator reseeds the global one
    theta = torch.zeros(D)
    m, v = torch.zeros(D), torch.zeros(D)
    dual = KappaDual(k_lo, k_hi, n_bins, alpha, enabled=False)
    edges = np.linspace(k_lo, k_hi, n_bins + 1)
    t0, g = time.time(), 0
    while True:
        if max_gens is not None and g >= max_gens:
            break
        if max_seconds is not None and time.time() - t0 >= max_seconds:
            break
        if max_episodes is not None and g * B >= max_episodes:
            break
        eps = torch.randn(pop // 2, D, generator=gen)
        cand = torch.cat([theta + sigma * eps, theta - sigma * eps])
        torch.manual_seed(seed * 1000 + g)
        T, q, k = sampler.sample(per, dev)                           # same draws for every member
        env.T, env.q_frac, env.kappa = T.repeat(pop), q.repeat(pop), k.repeat(pop)
        pol = ESResidualPolicy(base, cand, b_pi, A, dual, kscale=kscale)
        env.reset()
        pol.reset(env)
        obs = env.obs()                                   # after reset(): nu is set by the policy
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        C = env.cost_hs.view(pop, per).cpu().numpy()
        kk = k.cpu().numpy()
        bins = np.clip(np.digitize(kk, edges) - 1, 0, n_bins - 1)
        f, viol = np.zeros(pop), np.zeros(pop)
        fb = np.zeros((pop, n_bins))
        used = [b for b in range(n_bins) if (bins == b).sum() >= 10]
        for i in range(pop):
            pen = []
            for b in used:
                cb = C[i, bins == b]
                vio = max(0.0, cvar(cb, alpha) - kk[bins == b].mean())
                pen.append(vio)
                fb[i, b] = cb.mean() + rho * vio
            viol[i] = float(np.mean(pen)) if pen else 0.0
            f[i] = C[i].mean() + rho * viol[i]
        dual.update(np.tile(kk, pop), C.reshape(-1))                 # tracks nu only (dual is disabled)
        if bin_ranks and used:
            u = torch.as_tensor(np.mean([centred_ranks(fb[:, b]) for b in used], 0), dtype=torch.float)
        else:
            u = torch.as_tensor(centred_ranks(f), dtype=torch.float)
        grad = ((u[: pop // 2] - u[pop // 2:]).unsqueeze(1) * eps).sum(0) / (pop * sigma)
        g += 1
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        theta = theta - lr * (m / (1 - 0.9 ** g)) / ((v / (1 - 0.999 ** g)).sqrt() + 1e-8)
        rec = {"gen": g, "mean_hs": float(C.mean()), "cvar_hs": cvar(C.reshape(-1), alpha), "fit_mean": float(f.mean()),
               "fit_best": float(f.min()), "viol_mean": float(viol.mean()), "theta_norm": float(theta.norm()),
               "episodes": g * B, "time": time.time() - t0}
        if history is not None:
            history.append(rec)
        if snapshots is not None and snap_episodes and (g * B) // snap_episodes > ((g - 1) * B) // snap_episodes:
            snapshots[g * B] = theta.clone()
        if g % 5 == 0 or g == 1:
            log.info(" ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in rec.items()))
    return theta, dual, kscale


# ============================================================================= other evolution algorithms
@torch.no_grad()
def _population_fitness(env, base, cand, b_pi, A, dual, kscale, sampler, alpha, k_lo, k_hi, rho, n_bins, seed, g, bin_ranks):
    """Roll out a population [pop, D] on shared episode draws; returns (rank loss u, fitness f, violation, costs C, kappa)."""
    pop, B = cand.shape[0], env.B
    per = B // pop
    torch.manual_seed(seed * 1000 + g)
    T, q, k = sampler.sample(per, env.dev)
    env.T, env.q_frac, env.kappa = T.repeat(pop), q.repeat(pop), k.repeat(pop)
    pol = ESResidualPolicy(base, cand, b_pi, A, dual, kscale=kscale)
    env.reset()
    pol.reset(env)
    obs = env.obs()
    for _ in range(env.N):
        obs, _, _, _ = env.step(pol.act(env, obs))
    C = env.cost_hs.view(pop, per).cpu().numpy()
    kk = k.cpu().numpy()
    edges = np.linspace(k_lo, k_hi, n_bins + 1)
    bins = np.clip(np.digitize(kk, edges) - 1, 0, n_bins - 1)
    used = [b for b in range(n_bins) if (bins == b).sum() >= 10]
    f, viol, fb = np.zeros(pop), np.zeros(pop), np.zeros((pop, n_bins))
    for i in range(pop):
        pen = []
        for b in used:
            cb = C[i, bins == b]
            vio = max(0.0, cvar(cb, alpha) - kk[bins == b].mean())
            pen.append(vio)
            fb[i, b] = cb.mean() + rho * vio
        viol[i] = float(np.mean(pen)) if pen else 0.0
        f[i] = C[i].mean() + rho * viol[i]
    if bin_ranks and used:
        u = np.mean([centred_ranks(fb[:, b]) for b in used], 0)
    else:
        u = centred_ranks(f)
    return u, f, viol, C, kk


def train_evo(env, base, sampler, alpha: float, k_lo: float, k_hi: float, algo: str = "sepcma", b_pi: float = 2.0,
              pop: int = 32, sigma: float = 0.05, rho: float = 10.0, n_bins: int = 4, seed: int = 0,
              max_episodes: int = 200000, history: list | None = None, snapshots: dict | None = None,
              snap_episodes: int | None = None, kappa_interact: bool = True, bin_ranks: bool = True,
              elite_frac: float = 0.25, ga_truncation: int = 8, ars_lr: float = 0.02):
    """Same policy, objective, ranking and budget as train_es; a different search algorithm over theta.
      sepcma : CMA-ES with a diagonal covariance (Ros & Hansen 2008; `cma` package, CMA_diagonal), x0 = 0, sigma0 = sigma
      cem    : cross-entropy method with a diagonal Gaussian (Rubinstein 1999; Szita & Lorincz 2006): the best
               elite_frac of the population sets the next mean and std; extra noise sigma^2 * max(0, 1 - g/40) added
      ga     : truncation-selection genetic algorithm (Such et al. 2017): the best ga_truncation members are parents;
               the best one is kept unchanged (elitism), the others are children parent + sigma * N(0, I)
      ars    : Augmented Random Search (Mania, Guy & Recht 2018): pop / 2 antithetic directions, the best half of them
               (by max of the two returns) move theta by ars_lr / (b * std of their returns) * sum (r+ - r-) delta;
               returns = minus the rank losses used by every method; noise sigma
      snes   : separable natural evolution strategies (Schaul, Glasmachers & Schmidhuber 2011): NES rank utilities,
               eta_mu = 1, eta_sigma = (3 + ln D) / (5 sqrt D), initial standard deviation sigma
    Snapshots and the returned theta are the search centre (sepcma, cem, ars, snes) or the elite (ga)."""
    assert env.B % pop == 0
    dual = KappaDual(k_lo, k_hi, n_bins, alpha, enabled=False)
    A = env.n_actions
    D = ESResidualPolicy.n_params(env.OBS_DIM, base.hidden, A, kappa_interact)
    kscale = (0.5 * (k_lo + k_hi), 0.5 * (k_hi - k_lo)) if kappa_interact else None
    gen = torch.Generator().manual_seed(seed * 7919 + 17)
    t0, g = time.time(), 0
    if algo == "sepcma":
        import cma
        es = cma.CMAEvolutionStrategy(np.zeros(D), sigma, {"popsize": pop, "CMA_diagonal": True, "seed": seed + 1,
                                                          "verbose": -9, "tolfun": 0, "tolx": 0, "tolfunhist": 0})
        centre = torch.zeros(D)
    elif algo == "cem":
        mu, sd = torch.zeros(D), torch.full((D,), sigma)
        centre = mu
    elif algo == "ga":
        P = torch.cat([torch.zeros(1, D), sigma * torch.randn(pop - 1, D, generator=gen)])
        centre = torch.zeros(D)
    elif algo == "ars":
        assert pop % 2 == 0
        theta, ndir = torch.zeros(D), pop // 2
        topb = max(1, ndir // 2)
        centre = theta
    elif algo == "snes":
        mu, sd = torch.zeros(D), torch.full((D,), sigma)
        eta_s = (3 + math.log(D)) / (5 * math.sqrt(D))
        k = np.arange(1, pop + 1)
        util = np.maximum(0.0, math.log(pop / 2 + 1) - np.log(k))
        util = util / util.sum() - 1.0 / pop          # NES utilities, best rank first, sum 0
        centre = mu
    else:
        raise ValueError(algo)
    while g * env.B < max_episodes:
        if algo == "sepcma":
            X = np.array(es.ask())
            cand = torch.as_tensor(X, dtype=torch.float)
        elif algo == "cem":
            cand = mu + sd * torch.randn(pop, D, generator=gen)
        elif algo == "ars":
            dirs = torch.randn(ndir, D, generator=gen)
            cand = torch.cat([theta + sigma * dirs, theta - sigma * dirs])
        elif algo == "snes":
            s = torch.randn(pop, D, generator=gen)
            cand = mu + sd * s
        else:
            cand = P
        u, f, viol, C, kk = _population_fitness(env, base, cand, b_pi, A, dual, kscale, sampler, alpha, k_lo, k_hi, rho,
                                                n_bins, seed, g, bin_ranks)
        dual.update(np.tile(kk, pop), C.reshape(-1))
        order = np.argsort(u)
        if algo == "sepcma":
            es.tell(list(X), list(u))
            centre = torch.as_tensor(es.mean, dtype=torch.float)
        elif algo == "cem":
            el = cand[torch.as_tensor(order[: max(2, int(elite_frac * pop))])]
            mu = el.mean(0)
            sd = (el.var(0, unbiased=False) + sigma ** 2 * max(0.0, 1 - g / 40)).sqrt()
            centre = mu
        elif algo == "ars":
            rp, rm = -u[:ndir], -u[ndir:]                       # returns: higher is better
            keep = np.argsort(-np.maximum(rp, rm))[:topb]
            sr = float(np.concatenate([rp[keep], rm[keep]]).std()) + 1e-8
            step = torch.as_tensor(rp[keep] - rm[keep], dtype=torch.float) @ dirs[torch.as_tensor(keep)]
            theta = theta + ars_lr / (topb * sr) * step
            centre = theta
        elif algo == "snes":
            w = np.empty(pop)
            w[order] = util                                     # order: best (lowest rank loss) first
            w = torch.as_tensor(w, dtype=torch.float)
            mu = mu + sd * (w @ s)
            sd = sd * torch.exp(0.5 * eta_s * (w @ (s ** 2 - 1)))
            centre = mu
        else:
            par = cand[torch.as_tensor(order[:ga_truncation])]
            centre = par[0].clone()
            pick = torch.randint(0, ga_truncation, (pop - 1,), generator=gen)
            P = torch.cat([centre.unsqueeze(0), par[pick] + sigma * torch.randn(pop - 1, D, generator=gen)])
        g += 1
        rec = {"gen": g, "mean_hs": float(C.mean()), "cvar_hs": cvar(C.reshape(-1), alpha), "fit_mean": float(f.mean()),
               "fit_best": float(f.min()), "viol_mean": float(viol.mean()), "theta_norm": float(centre.norm()),
               "episodes": g * env.B, "time": time.time() - t0, "algo": algo}
        if history is not None:
            history.append(rec)
        if snapshots is not None and snap_episodes and (g * env.B) // snap_episodes > ((g - 1) * env.B) // snap_episodes:
            snapshots[g * env.B] = centre.clone()
        if g % 5 == 0 or g == 1:
            log.info(" ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in rec.items()))
    return centre, dual, kscale
