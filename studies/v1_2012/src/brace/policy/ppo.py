"""PPO on the CVaR Lagrangian with state augmentation (PDF 5A training procedure, step 6).

Per episode cost C (half-spread units). Rewards r_k = -cost_k, and at the last step
    r_N -= lambda(kappa) / (1 - alpha) * (C - nu(kappa))^+.
Options: EPOpt worst-beta filtering across several training models (A3/A4), mean-variance reward
shaping (A12: -eta (q_k/Q)^2), MOPO-style uncertainty penalty (A5), KL-to-prior penalty (AB-P3),
periodic adversary updates (BRACE), checkpoint/resume.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from brace.policy.cvar import KappaDual, cvar
from brace.utils.common import get_logger, save_json

log = get_logger("ppo")


@dataclass
class EpisodeSampler:
    """Per-episode randomisation of horizon, parent size and risk budget."""
    horizons: list
    q_lo: float
    q_hi: float
    k_lo: float
    k_hi: float
    fixed_kappa: float | None = None

    def sample(self, B, dev):
        # one horizon per batch: a mixed batch always waits for its longest episode (compute)
        h = float(self.horizons[int(torch.randint(0, len(self.horizons), (1,)))])
        T = torch.full((B,), h, device=dev)
        q = torch.exp(torch.empty(B, device=dev).uniform_(math.log(self.q_lo), math.log(self.q_hi)))
        if self.fixed_kappa is not None:
            k = torch.full((B,), float(self.fixed_kappa), device=dev)
        else:
            k = torch.empty(B, device=dev).uniform_(self.k_lo, self.k_hi)
        return T, q, k


class NeuralPolicy:
    """Wrapper so an ActorCritic can be evaluated like the schedule policies."""
    def __init__(self, ac, greedy=False, dual: KappaDual | None = None):
        self.ac, self.greedy, self.dual = ac, greedy, dual
        self.last_logits = None

    def reset(self, env):
        self.obs, self.priv, self.orc = [], [], []
        self.kl_sum = torch.zeros(env.B, device=env.dev)
        self.ent_sum = torch.zeros(env.B, device=env.dev)
        if self.dual is not None:
            env.nu = torch.as_tensor(self.dual.nu_of(env.kappa.cpu().numpy()), device=env.dev, dtype=torch.float)

    def act(self, env, obs):
        self.obs.append(obs)
        self.priv.append(env.privileged())
        orc = getattr(env.sim.model, "R", None)
        if self.ac.belief_kind == "oracle":
            self.orc.append(env.sim.mst["belief"].clone())
        O = torch.stack(self.obs, 1)
        P = torch.stack(self.priv, 1)
        R = torch.stack(self.orc, 1) if self.orc else None
        with torch.no_grad():
            logits, v, _, l0, b = self.ac(O, P, R)
        lg = logits[:, -1]
        p = torch.softmax(lg, -1)
        if l0 is not None:
            p0 = torch.softmax(l0[:, -1], -1)
            self.kl_sum += (p * (torch.log(p + 1e-9) - torch.log(p0 + 1e-9))).sum(-1)
        self.ent_sum += -(p * torch.log(p + 1e-9)).sum(-1)
        self.last_belief = b[:, -1] if b is not None else None
        return lg.argmax(-1) if self.greedy else torch.multinomial(p, 1).squeeze(-1)


class PPOTrainer:
    def __init__(self, cfg, envs: list, ac, sampler: EpisodeSampler, dual: KappaDual | None, alpha: float,
                 adversary=None, epopt_beta: float | None = None, inv_penalty: float = 0.0, mopo=None,
                 kl_coef: float = 0.0, run_dir: str | Path | None = None, seed: int = 0, lr: float | None = None):
        pc = cfg["policy"]["ppo"]
        self.cfg, self.envs, self.ac, self.sampler, self.dual, self.alpha = cfg, envs, ac, sampler, dual, alpha
        self.adv, self.epopt_beta, self.inv_penalty, self.mopo, self.kl_coef = adversary, epopt_beta, inv_penalty, mopo, kl_coef
        self.pc = pc
        params = [p for p in ac.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(params, lr=lr or pc["lr"])
        self.run_dir = Path(run_dir) if run_dir else None
        self.it = 0
        self.history = []
        self.seed = seed
        self.dev = envs[0].dev

    def eval_policy(self):
        return NeuralPolicy(self.ac, greedy=False, dual=self.dual)

    # ------------------------------------------------------------------ rollout
    def collect(self, env):
        T, q, k = self.sampler.sample(env.B, self.dev)
        env.T, env.q_frac, env.kappa = T, q, k
        if self.dual is not None:
            env.nu = torch.as_tensor(self.dual.nu_of(k.cpu().numpy()), device=self.dev, dtype=torch.float)
        obs = env.reset()
        O, P, A, LP, V, Rw, ORC = [], [], [], [], [], [], []
        for step in range(env.N):
            O.append(obs)
            P.append(env.privileged())
            if self.ac.belief_kind == "oracle":
                ORC.append(env.sim.mst["belief"].clone())
            a, lp, v, _ = self.ac.act(torch.stack(O, 1), torch.stack(P, 1), torch.stack(ORC, 1) if ORC else None)
            inv_frac = (env.sim.ag_inv / env.Q).clamp_min(0)
            pen = torch.zeros(env.B, device=self.dev)
            if self.mopo is not None:
                pen = pen + self.mopo(env)
            obs, cost, done, info = env.step(a)
            r = -cost - self.inv_penalty * inv_frac ** 2 - pen
            A.append(a); LP.append(lp); V.append(v); Rw.append(r)
        C = env.cost_hs
        if self.dual is not None and self.dual.enabled:
            lam = torch.as_tensor(self.dual.lam_of(k.cpu().numpy()), device=self.dev, dtype=torch.float)
            nu = torch.as_tensor(self.dual.nu_of(k.cpu().numpy()), device=self.dev, dtype=torch.float)
            Rw[-1] = Rw[-1] - lam / (1 - self.alpha) * (C - nu).clamp_min(0)
        batch = {"obs": torch.stack(O, 1), "priv": torch.stack(P, 1), "act": torch.stack(A, 1),
                 "logp": torch.stack(LP, 1), "val": torch.stack(V, 1), "rew": torch.stack(Rw, 1),
                 "cost": C, "kappa": k, "bps": env.cost_bps}
        if ORC:
            batch["orc"] = torch.stack(ORC, 1)
        return batch

    def _gae(self, rew, val):
        B, N = rew.shape
        adv = torch.zeros_like(rew)
        last = torch.zeros(B, device=rew.device)
        lam = self.pc["gae_lambda"]
        for t in reversed(range(N)):
            nv = val[:, t + 1] if t + 1 < N else torch.zeros(B, device=rew.device)
            delta = rew[:, t] + nv - val[:, t]
            last = delta + lam * last
            adv[:, t] = last
        return adv, adv + val

    # ------------------------------------------------------------------ update
    def update(self, batch):
        pc = self.pc
        adv, ret = self._gae(batch["rew"], batch["val"])
        advn = (adv - adv.mean()) / (adv.std() + 1e-8)
        B = batch["obs"].shape[0]
        mb = max(1, B // pc["minibatches"])
        stats = []
        for ep in range(pc["epochs"]):
            perm = torch.randperm(B, device=self.dev)
            for i in range(0, B, mb):
                idx = perm[i:i + mb]
                logits, v, aux, l0, _ = self.ac(batch["obs"][idx], batch["priv"][idx],
                                                batch["orc"][idx] if "orc" in batch else None)
                logp_all = torch.log_softmax(logits, -1)
                lp = logp_all.gather(-1, batch["act"][idx].unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(lp - batch["logp"][idx])
                a_ = advn[idx]
                pg = -torch.min(ratio * a_, ratio.clamp(1 - pc["clip"], 1 + pc["clip"]) * a_).mean()
                vl = F.smooth_l1_loss(v, ret[idx])
                p = logp_all.exp()
                ent = -(p * logp_all).sum(-1).mean()
                loss = pg + pc["vf_coef"] * vl - self.ent_coef * ent + 0.1 * aux
                if self.kl_coef > 0 and l0 is not None:
                    kl = (p * (logp_all - torch.log_softmax(l0, -1))).sum(-1).mean()
                    loss = loss + self.kl_coef * kl
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.parameters(), pc["max_grad_norm"])
                self.opt.step()
                stats.append([pg.item(), vl.item(), ent.item(), float(aux)])
        return np.mean(stats, 0)

    # ------------------------------------------------------------------ loop
    def train(self, iterations: int, log_every: int = 1, envs_per_iter: int | None = None, eval_fn=None):
        t0 = time.time()
        self._try_resume()
        while self.it < iterations:
            frac = self.it / max(1, iterations - 1)
            self.ent_coef = self.pc["ent_coef"] * (1 - frac) + 0.001 * frac
            if self.adv is not None and self.it % self.adv.every == 0:
                self.adv.update(self, self.it)
            pool = self.envs
            if envs_per_iter is not None and envs_per_iter < len(self.envs):
                ids = np.random.choice(len(self.envs), envs_per_iter, replace=False)
                pool = [self.envs[i] for i in ids]
            batches = [self.collect(e) for e in pool]
            if self.epopt_beta is not None and len(batches) > 1:
                means = [b["cost"].mean().item() for b in batches]
                n_keep = max(1, int(math.ceil(self.epopt_beta * len(batches))))
                keep = np.argsort(means)[::-1][:n_keep]                # worst models (CVaR across models)
                used = [batches[i] for i in keep]
            else:
                used = batches
            batch = {k: torch.cat([b[k] for b in used]) for k in used[0]}
            allc = torch.cat([b["cost"] for b in batches]).cpu().numpy()
            allk = torch.cat([b["kappa"] for b in batches]).cpu().numpy()
            dstat = self.dual.update(allk, allc) if self.dual is not None else {}
            st = self.update(batch)
            rec = {"it": self.it, "mean_hs": float(allc.mean()), "cvar_hs": cvar(allc, self.alpha),
                   "mean_bps": float(torch.cat([b["bps"] for b in batches]).mean()), "pg": st[0], "vl": st[1],
                   "ent": st[2], "aux": st[3], "time": time.time() - t0,
                   "lam_mean": float(np.mean(self.dual.lam)) if self.dual is not None else 0.0}
            if self.adv is not None:
                rec.update(self.adv.last_stats)
            self.history.append(rec)
            if self.it % log_every == 0:
                log.info(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            self.it += 1
            if self.run_dir is not None and (self.it % 5 == 0 or self.it == iterations):
                self.save()
        return self.history

    # ------------------------------------------------------------------ checkpointing
    def save(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        st = {"ac": self.ac.state_dict(), "opt": self.opt.state_dict(), "it": self.it, "history": self.history,
              "dual": self.dual.state_dict() if self.dual is not None else None,
              "adv": self.adv.state_dict() if self.adv is not None else None,
              "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                      "numpy": np.random.get_state()}}
        tmp = self.run_dir / "ckpt.pt.tmp"
        torch.save(st, tmp)
        tmp.replace(self.run_dir / "ckpt.pt")

    def _try_resume(self):
        if self.run_dir is None:
            return
        p = self.run_dir / "ckpt.pt"
        if not p.exists():
            return
        st = torch.load(p, map_location=self.dev)
        self.ac.load_state_dict(st["ac"])
        self.opt.load_state_dict(st["opt"])
        self.it, self.history = st["it"], st["history"]
        if self.dual is not None and st["dual"] is not None:
            self.dual.load_state_dict(st["dual"])
        if self.adv is not None and st["adv"] is not None:
            self.adv.load_state_dict(st["adv"])
        # map_location moved the saved RNG states to the GPU; the setters need CPU ByteTensors
        torch.set_rng_state(st["rng"]["torch"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in st["rng"]["cuda"]])
        np.random.set_state(st["rng"]["numpy"])
        log.info(f"resumed from {p} at iteration {self.it}")
