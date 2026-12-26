"""Shared experiment utilities: samplers, policy artifacts, evaluation with common random numbers."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from brace.baselines.learned import DQNPolicy, LNActor, LNPolicy
from brace.baselines.schedules import ParametricPolicy, SchedulePolicy
from brace.policy.cvar import KappaDual
from brace.policy.networks import ActorCritic, PriorNet, QNet
from brace.policy.ppo import EpisodeSampler, NeuralPolicy
from brace.sim.env import ExecEnv
from brace.sim.factory import load_params, make_env
from brace.utils.common import CKPT, RESULTS, load_json, save_json

POLICY_DIR = CKPT / "policies"


def kappa_range() -> dict:
    p = RESULTS / "prior" / "kappa_range.json"
    return load_json(p) if p.exists() else {"k_lo": 2.0, "k_hi": 10.0, "k_ref": 6.0}


def train_sampler(cfg, fixed_kappa=None) -> EpisodeSampler:
    ex = cfg["execution"]
    kr = kappa_range()
    return EpisodeSampler([60.0 * h for h in ex["horizons_min"]], ex["q_over_v"][0], ex["q_over_v"][1],
                          kr["k_lo"], kr["k_hi"], fixed_kappa)


# ----------------------------------------------------------------------------- artifacts
def save_policy(path: Path, kind: str, spec: dict, state=None, meta=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.resolve()
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        torch.save({"type": kind, "spec": spec, "state": state, "meta": meta or {}}, staged)
        staged.replace(target)


def build_ac(spec: dict, d_obs: int, d_priv: int, n_actions: int, dev="cuda", home=None):
    prior = None
    if spec.get("prior_path"):
        pp = Path(spec["prior_path"])
        if home is not None:                     # linked policy (load_policy): the prior of the study it was trained in
            pp = Path(home) / pp.name
        elif not pp.exists():                    # study root copied to another machine: use its own prior
            pp = CKPT / pp.name
        pst = torch.load(pp, map_location=dev)
        prior = PriorNet(d_obs, n_actions).to(dev)
        prior.load_state_dict(pst["state"])
    ac = ActorCritic(d_obs, d_priv, n_actions, hidden=spec.get("hidden", 64), mode=spec.get("mode", "residual"),
                     b_pi=spec.get("b_pi", 2.0), belief=spec.get("belief", "switching"), R=spec.get("R", 3),
                     critic=spec.get("critic", "history_state"), prior=prior,
                     memoryless=spec.get("memoryless", False), no_deep=spec.get("no_deep", False)).to(dev)
    return ac


class BudgetSchedule:
    """Stage D ac_budget: Almgren-Chriss whose urgency, per episode, minimises mean + rho * max(0, CVaR - kappa) over the
    urgency grid, using the mean and CVaR measured once per urgency on the training simulator."""
    def __init__(self, spec):
        self.spec = spec

    def reset(self, env):
        sp = self.spec
        m = torch.tensor(sp["mean"], device=env.dev)
        c = torch.tensor(sp["cvar"], device=env.dev)
        score = m.unsqueeze(0) + sp["rho"] * (c.unsqueeze(0) - env.kappa.unsqueeze(-1)).clamp_min(0)   # [B, grid]
        kT = torch.tensor(sp["grid"], device=env.dev, dtype=torch.float)[score.argmin(-1)]
        self.s = SchedulePolicy(kind=sp["kind"], placement=sp["placement"], kappaT=kT)
        self.s.reset(env)

    def act(self, env, obs):
        return self.s.act(env, obs)


class EnsemblePolicy:
    """Stage D seed ensemble: average of the members' action probabilities, most probable action. Each member sees the
    observation it would see alone (its own CVaR multiplier nu, observation column 11)."""
    NU_COL = 11

    def __init__(self, members):
        self.members = members

    def reset(self, env):
        self.nu = []
        for m in self.members:
            m.reset(env)
            self.nu.append(env.nu.clone())

    def act(self, env, obs):
        p = 0
        for m, nu in zip(self.members, self.nu):
            o = obs.clone()
            o[:, self.NU_COL] = obs[:, self.NU_COL] + (nu - env.nu) / 10.0
            p = p + torch.softmax(m.logits(env, o), -1)
        return p.argmax(-1)


def load_policy(path, dev="cuda", greedy=True, _home=None):
    """A policy refers to other files of the study it was trained in: the base policy of a hybrid, the members of an
    ensemble, the behaviour prior. A policy reached through a symlink (A11 run-id tag nas -> the main study's file)
    takes all of them from that study (_home = its checkpoints folder), never from the root evaluating it."""
    path = Path(path)
    if _home is None and path.is_symlink():
        _home = path.resolve().parent.parent
        print(f"linked policy {path.name}: base / members / prior from {_home}", flush=True)
    pol_dir = _home / "policies" if _home is not None else path.parent
    a = torch.load(path, map_location=dev)
    t, spec = a["type"], a["spec"]
    if t == "schedule":
        return SchedulePolicy(**spec)
    if t == "schedule_budget":             # stage D ac_budget: urgency chosen per requested budget
        return BudgetSchedule(spec)
    if t == "ensemble":                    # stage D seed ensemble
        return EnsemblePolicy([load_policy(pol_dir / f"{m}.pt", dev, greedy=True, _home=_home)
                               for m in spec["members"]])
    if t == "parametric":
        return ParametricPolicy(torch.tensor(spec["theta"], dtype=torch.float))
    if t == "neural":
        ac = build_ac(spec, spec["d_obs"], spec["d_priv"], spec["n_actions"], dev, home=_home)
        ac.load_state_dict(a["state"]["ac"])
        ac.eval()
        dual = None
        if a["state"].get("dual"):
            dual = KappaDual(0, 1, 1, 0.95)
            dual.load_state_dict(a["state"]["dual"])
        return NeuralPolicy(ac, greedy=greedy, dual=dual)
    if t == "es_linear":
        from brace.policy.es import ACBase, DQNBase, ESResidualPolicy, PPOBase, PriorBase
        if spec["base"] == "ac":
            base = ACBase(load_policy(pol_dir / f"{spec['base_rid']}.pt", dev, _home=_home))
        elif spec["base"] == "ppo":
            base = PPOBase(load_policy(pol_dir / f"{spec['base_rid']}.pt", dev, greedy=True, _home=_home).ac)
        elif spec["base"] == "dqn":
            base = DQNBase(load_policy(pol_dir / f"{spec['base_rid']}.pt", dev, _home=_home))
        elif spec["base"] == "mmm":                    # v4 (PLAN_V4_overlay.md): SNES correction on top of MMM
            from brace.v3.overlay import MMMBase
            base = MMMBase(spec["base_kT"])
        else:
            prior = PriorNet(spec["d_obs"], spec["n_actions"]).to(dev)
            pp = Path(spec["prior_path"])
            if _home is not None:                # linked policy: the prior of the study it was trained in
                pp = _home / pp.name
            elif not pp.exists():                # study root copied to another machine: use its own prior
                pp = CKPT / pp.name
            prior.load_state_dict(torch.load(pp, map_location=dev)["state"])
            prior.eval()
            base = PriorBase(prior)
        dual = KappaDual(0, 1, 1, 0.95)
        dual.load_state_dict(a["state"]["dual"])
        return ESResidualPolicy(base, a["state"]["theta"].to(dev), spec["b_es"], spec["n_actions"], dual,
                                kscale=tuple(spec["kscale"]) if spec.get("kscale") else None)
    if t == "dqn":
        q = QNet(7, len(a["state"]["actions"])).to(dev)
        q.load_state_dict(a["state"]["q"])
        return DQNPolicy(q, a["state"]["actions"])
    if t == "ln":
        actor = LNActor(spec["d_obs"]).to(dev)
        actor.load_state_dict(a["state"])
        return LNPolicy(actor)
    raise ValueError(t)


# ----------------------------------------------------------------------------- evaluation
EVAL_CACHE: dict = {}


def eval_env(family: str, cfg, assets, B, seed=12345, params="train", **kw) -> ExecEnv:
    key = (family, tuple(assets), B, seed, params, json.dumps(kw, sort_keys=True, default=str))
    if key not in EVAL_CACHE:
        P = load_params(params)
        EVAL_CACHE[key] = make_env(family, P, cfg, assets, B, seed=seed, **kw)
    return EVAL_CACHE[key]


def episode_draws(cfg, B, seed, horizons=None, q_range=None, kappa=None):
    """Deterministic per-episode (T, q, kappa) draws shared by every evaluated policy (CRN)."""
    g = torch.Generator().manual_seed(seed)
    ex = cfg["execution"]
    hs = horizons or [60.0 * h for h in ex["horizons_min"]]
    T = torch.tensor(hs)[torch.randint(0, len(hs), (B,), generator=g)]
    lo, hi = q_range or ex["q_over_v"]
    q = torch.exp(torch.empty(B).uniform_(np.log(lo), np.log(hi), generator=g))
    k = torch.full((B,), float(kappa if kappa is not None else kappa_range()["k_ref"]))
    return T, q, k


def evaluate(policy, env: ExecEnv, draws, rewind: int = 0, collect_actions=False) -> pd.DataFrame:
    env.sim._n_resets = rewind - 1                      # common random numbers across policies
    T, q, k = (x.to(env.dev) for x in draws)
    env.T, env.q_frac, env.kappa = T, q, k
    env.reset()
    policy.reset(env)
    obs = env.obs()          # built after policy.reset: nu (set there) was one evaluation stale at step 0 before 2026-11-12
    acts = []
    for _ in range(env.N):
        a = policy.act(env, obs)
        if collect_actions and not isinstance(a, tuple):
            acts.append(a.cpu().numpy())
        obs, _, _, _ = env.step(a)
    s = env.summary()
    df = pd.DataFrame({"is_bps": s["is_bps"].cpu().numpy(), "is_hs": s["is_hs"].cpu().numpy(),
                       "completed": s["completed"].cpu().numpy(), "asset": [env.tab.names[i] for i in s["asset"].cpu().numpy()],
                       "T": T.cpu().numpy(), "q_frac": q.cpu().numpy(), "kappa": k.cpu().numpy(),
                       "n_mo": s["n_mo"].cpu().numpy(), "n_lim": s["n_lim"].cpu().numpy(),
                       "hs_bps": (0.5 * env.tab.tick_bps[env.asset]).cpu().numpy()})
    if s["occupancy"] is not None:
        df["occupancy"] = s["occupancy"].cpu().numpy()
    if isinstance(policy, NeuralPolicy):
        df["kl_prior"] = (policy.kl_sum / env.N).cpu().numpy()
    if collect_actions and acts:
        df["actions"] = list(np.stack(acts, 1))
    df.attrs["overflow"] = s["overflow"]
    return df
