"""Method registry: train any method of the experimental design in a given training family.

Names
  schedules (no learning, validation selection only): twap, vwap, pov, twap_l1, cj, imb, best_expert,
      ac_cal (Almgren-Chriss urgency chosen on the training sim), ow (Obizhaeva-Wang, resilience
      estimated), a9_kl (entropic / KL-robust urgency), a9_amb (ambiguity-averse urgency)
  a11            CMA-ES parametric adaptive schedule
  ddqn_mo, ddqn_place   Double-DQN (Espana et al. 2025), market orders only / with placement
  lnac           logistic-normal actor-critic (Cheridito & Weiss 2025)
  ppo_mv, ppo_dr recurrent PPO with mean-variance reward shaping, without / with domain randomisation
  stack          the BRACE policy stack (prior + bounded residual + belief + history-state critic +
                 kappa-conditioned CVaR Lagrangian), trained in `family`
  brace / brace_lik / brace_know / brace_mean / rambo   stack + adversary variant (QR-R)
  a3             stack on posterior draws of the QR-Hawkes simulator, EPOpt CVaR across draws
  a4             stack on the cross-family ensemble {qr, hawkes, sdhawkes, mdqr}, EPOpt
  mopo           stack + ensemble-disagreement penalty (A5)
  es             evolution strategies for a bounded linear residual on the behaviour prior, risk budget in the score
  ppo_es         hybrid: PPO first (the `stack` policy of the same family and seed), then an ES-searched bounded
                 correction on top of the frozen PPO actor (brace/policy/es.py); snapshot chosen on the validation simulator
  cma, cem, ga   the same correction on the behaviour prior, searched by separable CMA-ES, the cross-entropy method or a
                 genetic algorithm instead of OpenAI-ES (es.train_evo)
  ppo_cma, ppo_cem, ppo_ga, a2c_es   the same on top of a trained PPO (`stack`) or A2C (`a2c`) policy
  a2c            the BRACE policy stack trained by advantage actor-critic: the PPO trainer with one pass over each
                 batch in 16 minibatches, no ratio clipping, learning rate 7e-4
Overrides (dict) modify the stack: belief, critic, mode, b_pi, fixed_kappa, no_aug, iterations, ...
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from brace.adv.adversary import Adversary, build_val_cache
from brace.baselines.learned import (MOPOPenalty, train_cmaes, train_ddqn, train_lnac, run_policy_batch)
from brace.baselines.schedules import SchedulePolicy, expert_set
from brace.calib.qr_calib import calibrate_qr
from brace.calib.seqdata import asset_sequence
from brace.data.lobster import load_events
from brace.exp.common import (POLICY_DIR, build_ac, kappa_range, save_policy, train_sampler)
from brace.policy.cvar import KappaDual, cvar
from brace.policy.ppo import PPOTrainer
from brace.sim.env import ExecEnv
from brace.sim.factory import asset_indices, load_params, make_env, make_model
from brace.utils.common import CKPT, DATA_PROC, RESULTS, Timer, get_logger, run_done, run_record, save_json, set_seed

log = get_logger("methods")
SCHEDULES = {"twap": dict(kind="twap", placement=0), "twap_l1": dict(kind="twap", placement=1),
             "vwap": dict(kind="vwap", placement=0), "pov": dict(kind="pov", placement=0),
             "cj": dict(kind="twap", placement=1, behind_mo=0.05), "imb": dict(kind="twap", placement=0, imb_threshold=0.2)}
# evolution-searched corrections: method -> (RL base method or None for the behaviour prior, search algorithm)
EVO_METHODS = {"es": (None, "openai"), "ppo_es": ("stack", "openai"), "cma": (None, "sepcma"), "cem": (None, "cem"),
               "ga": (None, "ga"), "ppo_cma": ("stack", "sepcma"), "ppo_cem": ("stack", "cem"), "ppo_ga": ("stack", "ga"),
               "a2c_es": ("a2c", "openai"),
               # stage B (configs/n25_search.yaml): the rest of the deep-RL x evolution grid, ARS and SNES
               "a2c_cma": ("a2c", "sepcma"), "a2c_cem": ("a2c", "cem"), "a2c_ga": ("a2c", "ga"), "a2c_ars": ("a2c", "ars"),
               "a2c_snes": ("a2c", "snes"), "dqn_es": ("ddqn_place", "openai"), "dqn_cma": ("ddqn_place", "sepcma"),
               "dqn_cem": ("ddqn_place", "cem"), "dqn_ga": ("ddqn_place", "ga"), "dqn_ars": ("ddqn_place", "ars"),
               "dqn_snes": ("ddqn_place", "snes"), "ars": (None, "ars"), "snes": (None, "snes"),
               "ppo_ars": ("stack", "ars"), "ppo_snes": ("stack", "snes"),
               # stage C: OpenAI-ES on the robust part-1 bases (ppo_es with family qrr / tag it200 covers the PPO ones)
               "brace_es": ("brace", "openai"), "a4_es": ("a4", "openai"),
               # stage D: the same correction on top of the calibrated Almgren-Chriss schedule (ac_cal@qrr_s0)
               "ac_es": ("ac_cal", "openai"), "ac_cma": ("ac_cal", "sepcma"), "ac_cem": ("ac_cal", "cem"),
               "ac_ga": ("ac_cal", "ga")}
# stage D seed ensembles: method -> member run ids (configs/n25_search.yaml, stage_d.new_candidates.seed_ensembles)
ENSEMBLES = {"ens_a2c_ga": [f"a2c_ga@qr_s{s}" for s in range(5)], "ens_ppo_cma": [f"ppo_cma@qr_s{s}" for s in range(5)],
             "ens_ppo_es_qrr": [f"ppo_es@qrr_s{s}" for s in range(5)]}
AC_BUDGET_GRID = (0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16)
STACK_ADV = {"brace": "revised", "brace_lik": "likelihood", "brace_know": "knowledge", "brace_mean": "revised",
             "rambo": "rambo"}


def run_id_of(method, family, seed, tag=""):
    return f"{method}@{family}{('_' + tag) if tag else ''}_s{seed}"


def policy_path(rid):
    return POLICY_DIR / f"{rid}.pt"


# ----------------------------------------------------------------------------- helpers
DR_FIELDS = ("lam_qr", "inv_cdf", "inv_move_cdf", "size_cdf", "theta", "theta_reinit", "tick_bps", "aes", "vd_units",
             "sigma_d", "event_rate", "large_tick", "c_stab", "n_med")


def copy_tables_(dst, src):
    """v2: overwrite a simulator's tables in place with another calibration of the same assets (day randomisation).
    In-place copies keep the tensors' addresses, so captured CUDA graphs see the new values."""
    assert list(dst.names) == list(src.names)
    for f in DR_FIELDS:
        getattr(dst, f).copy_(getattr(src, f))
    for i, s in enumerate(src.init_states):
        dst.init_states[i] = s


def _train_env(family, P, cfg, B, seed, assets=None, **kw):
    return make_env(family, P, cfg, assets or cfg["data"]["train_assets"], B, seed=seed, **kw)


def _select_schedule(cfg, env, sampler, candidates: dict, objective):
    """Validation selection among schedule candidates (same CRN draws for all)."""
    T, q, k = sampler.sample(env.B, env.dev)
    res = {}
    for name, spec in candidates.items():
        env.sim._n_resets = -1
        env.T, env.q_frac, env.kappa = T, q, k
        pol = SchedulePolicy(**spec)
        obs = env.reset()
        pol.reset(env)
        for _ in range(env.N):
            obs, _, _, _ = env.step(pol.act(env, obs))
        res[name] = env.cost_hs.cpu().numpy()
    scores = {n: objective(c) for n, c in res.items()}
    best = min(scores, key=scores.get)
    return best, scores


def _posterior_draw(tab_base, counts, dev, gen):
    """Gamma-Poisson posterior draw of QR intensities and Beta draw of theta (A3)."""
    lam = tab_base.lam_qr.clone()
    for a, (cnt, tat) in enumerate(counts):
        shape = torch.as_tensor(cnt, dtype=torch.float, device=dev) + 1.0
        rel = torch.distributions.Gamma(shape, shape).sample()          # posterior relative noise, mean 1
        lam[a] = lam[a] * rel
    th = (tab_base.theta + 0.03 * torch.randn(len(tab_base.theta), generator=gen).to(dev)).clamp(0.05, 0.98)
    return lam, th


def _mdqr_ensemble(cfg, P, dev, n=4):
    path = CKPT / "mdqr_ensemble.pt"
    if path.exists():
        return torch.load(path, map_location=dev)
    from brace.calib.fit import fit_mdqr
    K, smx = cfg["data"]["K"], cfg["data"]["size_max"]
    assets = cfg["data"]["assets"]
    tr = [asset_sequence(tk, "train", K, smx, per_day_cap=cfg["residual"].get("per_day_cap")) for tk in assets]
    va = [asset_sequence(tk, "val", K, smx, per_day_cap=cfg["residual"].get("per_day_cap")) for tk in assets]
    sds = []
    rng = np.random.default_rng(7)
    for m in range(n):
        boot = []
        for s in tr:                       # block bootstrap of the training stream
            nb = 20
            edges = np.linspace(0, s["n"], nb + 1).astype(int)
            pick = rng.integers(0, nb, nb)
            idx = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in pick])
            boot.append({k: (v[idx] if isinstance(v, np.ndarray) else len(idx)) for k, v in s.items()})
        net, _ = fit_mdqr(cfg, P["tables"], boot, va, list(range(len(assets))), epochs=4, seed=100 + m, dev=dev)
        sds.append({k: v.cpu() for k, v in net.state_dict().items()})
    torch.save(sds, path)
    return sds


def _mopo_heads(cfg, P, dev):
    from brace.sim.models import MDQRNet
    K = P["tables"].K
    heads = []
    for sd in _mdqr_ensemble(cfg, P, dev):
        net = MDQRNet(4 * K + 2, K, len(P["tables"].names)).to(dev)
        net.load_state_dict(sd)
        net.eval()
        heads.append(net)

    class Pen:
        def __init__(self, lam_u=0.5):
            self.lam_u = lam_u

        @torch.no_grad()
        def __call__(self, env):
            s = env.sim
            outs = [torch.log(torch.nn.functional.softplus(h(s.q, s.last_type, s.asset)[0]) + 1e-6) for h in heads]
            return self.lam_u * torch.stack(outs).std(0).mean(-1)
    return Pen()


def make_adversary(cfg, P, model, variant, train_assets, dev, seed, eps_mult=None, target=None, B_score=512):
    K, smx = cfg["data"]["K"], cfg["data"]["size_max"]
    names = P["tables"].names
    ids = [names.index(t) for t in names]
    key = f"val_cache_b{float(model.b)}_{'notrade' if not model.trade_inputs else 'std'}.pt"
    cpath = CKPT / key
    if cpath.exists():
        cache = {k: v.to(dev) for k, v in torch.load(cpath, map_location=dev).items()}
    else:
        va = [asset_sequence(tk, "val", K, smx, per_day_cap=cfg["residual"].get("per_day_cap")) for tk in names]
        cache = build_val_cache(model, P["tables"], va, ids, K, dev=dev, max_events=15000)
        import os
        tmp = cpath.with_suffix(f".{os.getpid()}.tmp")       # per process: several runs may build the cache at once
        torch.save({k: v.cpu() for k, v in cache.items()}, tmp)
        tmp.replace(cpath)
    eps = P["eps"].to(dev).float()
    base = P["base_val_ll"].to(dev).float()
    alpha = cfg["execution"]["alpha"]
    from brace.sim.factory import with_fill_eta
    art = with_fill_eta(cfg, "qrr", P["tables"], None, dev)          # A12 roots only (None elsewhere: unchanged)
    mk = lambda B, s: ExecEnv(P["tables"], model, B, asset_indices(P, train_assets, B, dev), cfg, seed=s, score=True,
                              device=dev, artifacts=art)
    adv = Adversary(model, P["tables"], cfg, cache, eps, base, mk(B_score, seed + 501), mk(256, seed + 502),
                    mk(256, seed + 503), variant=variant, eps_mult=eps_mult, target=target, alpha=alpha)
    return adv


# ----------------------------------------------------------------------------- main entry
def train_method(cfg, method: str, family: str = "qrr", seed: int = 0, overrides: dict | None = None,
                 tag: str = "", dev="cuda", force=False, params="train") -> str:
    ov = overrides or {}
    rid = run_id_of(method, family, seed, tag)
    if not force and run_done("train", rid) and policy_path(rid).exists():
        return rid
    set_seed(seed)
    timer = Timer()
    P = load_params(params, dev)
    B = cfg["policy"]["n_envs"]
    sampler = train_sampler(cfg, ov.get("fixed_kappa"))
    if "q_range" in ov:
        sampler.q_lo, sampler.q_hi = ov["q_range"]
    alpha = ov.get("alpha", cfg["execution"]["alpha"])
    kr = kappa_range()
    hist = []
    meta = {"method": method, "family": family, "seed": seed, "overrides": ov}
    run_record("train", rid, cfg, "running", meta)
    iters = ov.get("iterations", cfg["policy"]["iterations"])
    artifacts = ov.get("artifacts")

    # ------------------------------------------------------------ schedules
    if method in SCHEDULES:
        save_policy(policy_path(rid), "schedule", SCHEDULES[method], meta=meta)
    elif method in ("ac_lo", "ac_lo_imb"):
        # v2 (docs/DESIGN.md 2.3, hypothesis H8): Almgren-Chriss schedule with passive child orders. ac_lo posts each
        # child order at the best quote and crosses with a market order when behind its own trajectory by more than
        # tau (Cartea & Jaimungal 2015); ac_lo_imb stays passive only while the queue imbalance favours a seller
        # and the order is on schedule (Cartea, Donnelly & Jaimungal 2018; Lehalle & Mounjid 2017). Urgency,
        # tau and the imbalance threshold are chosen on the training simulator by the ac_cal objective (mean cost
        # plus 10 x the excess of CVaR over the reference budget).
        env = _train_env(family, P, cfg, 1024, seed, artifacts=artifacts)
        obj = lambda c: c.mean() + 10 * max(0, cvar(c, alpha) - kr["k_ref"])
        if method == "ac_lo":
            cands = {f"ac{k}_tau{t}": dict(kind="ac", placement=1, kappaT=k, behind_mo=t, v2_own_schedule=True)
                     for k in (0.01, 0.5, 1, 2, 3, 4, 6) for t in (0.02, 0.05, 0.1, 0.2)}
        else:
            cands = {f"ac{k}_tau{t}_imb{i}": dict(kind="ac", placement=1, kappaT=k, behind_mo=t, imb_threshold=i,
                                                   v2_combined=True)
                     for k in (0.5, 1, 2, 4) for t in (0.05, 0.1, 0.2) for i in (-0.2, 0.0, 0.2, 0.4)}
        best, sc = _select_schedule(cfg, env, sampler, cands, obj)
        save_policy(policy_path(rid), "schedule", cands[best], meta={**meta, "selection": sc, "chosen": best})

    elif method in ("ac_cal", "a9_kl", "a9_amb", "ow", "best_expert"):
        env = _train_env(family, P, cfg, 1024, seed, artifacts=artifacts)
        if method == "ow":
            cands = {f"ow_{r}": dict(kind="ow", placement=0, rho=r) for r in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)}
            best, sc = _select_schedule(cfg, env, sampler, cands, lambda c: c.mean())
        elif method == "best_expert":
            cands = {n: dict(kind=p.kind, placement=p.placement, kappaT=p.kappaT, behind_mo=p.behind_mo,
                             imb_threshold=p.imb_threshold) for n, p in expert_set().items()}
            best, sc = _select_schedule(cfg, env, sampler, cands,
                                        lambda c: c.mean() + 10 * max(0, cvar(c, alpha) - kr["k_ref"]))
        else:
            cands = {f"ac_{k}": dict(kind="ac", placement=0, kappaT=k) for k in (0.01, 0.5, 1, 2, 3, 4, 6)}
            if method == "ac_cal":       # mean subject to the CVaR budget at kappa_ref
                obj = lambda c: c.mean() + 10 * max(0, cvar(c, alpha) - kr["k_ref"])
                best, sc = _select_schedule(cfg, env, sampler, cands, obj)
            elif method == "a9_kl":      # KL-robust: entropic risk (1/theta) log E exp(theta C)
                th = 0.3
                obj = lambda c: float(np.log(np.mean(np.exp(th * (c - c.max())))) / th + c.max())
                best, sc = _select_schedule(cfg, env, sampler, cands, obj)
            else:                        # ambiguity-averse: worst case over +-20% intensity scale
                worst = {}
                for sc_ in (0.8, 1.0, 1.2):
                    e2 = _train_env(family, P, cfg, 1024, seed, scale=sc_)
                    _, s2 = _select_schedule(cfg, e2, sampler, cands, lambda c: c.mean())
                    for kk, vv in s2.items():
                        worst[kk] = max(worst.get(kk, -1e9), vv)
                best = min(worst, key=worst.get)
                sc = worst
        spec = cands[best]
        save_policy(policy_path(rid), "schedule", spec, meta={**meta, "selection": sc, "chosen": best})

    elif method == "ac_budget":           # stage D: urgency chosen per requested budget (mean, CVaR per urgency stored)
        env = _train_env(family, P, cfg, 1024, seed, artifacts=artifacts)
        cands = {k: dict(kind="ac", placement=0, kappaT=k) for k in AC_BUDGET_GRID}
        _, mc = _select_schedule(cfg, env, sampler, cands, lambda c: (float(c.mean()), float(cvar(c, alpha))))
        spec = {"kind": "ac", "placement": 0, "grid": list(AC_BUDGET_GRID), "mean": [mc[k][0] for k in AC_BUDGET_GRID],
                "cvar": [mc[k][1] for k in AC_BUDGET_GRID], "rho": 10.0}
        save_policy(policy_path(rid), "schedule_budget", spec, meta=meta)
    elif method in ENSEMBLES:             # stage D: seed ensemble, no training
        for m in ENSEMBLES[method]:
            assert policy_path(m).exists(), f"ensemble member {m} missing"
        save_policy(policy_path(rid), "ensemble", {"members": ENSEMBLES[method]}, meta=meta)

    # ------------------------------------------------------------ A11
    elif method == "a11":
        env = _train_env(family, P, cfg, 1200, seed, artifacts=artifacts)
        theta, f = train_cmaes(env, sampler, alpha, ov.get("fixed_kappa", kr["k_ref"]), popsize=12,
                               gens=ov.get("gens", 25), seed=seed, history=hist)
        save_policy(policy_path(rid), "parametric", {"theta": theta.tolist()}, meta={**meta, "f": f})

    # ------------------------------------------------------------ DDQN / LN-AC
    elif method in ("ddqn_mo", "ddqn_place"):
        env = _train_env(family, P, cfg, B, seed, artifacts=artifacts)
        pol = train_ddqn(env, sampler, iterations=iters, placement=(method == "ddqn_place"), seed=seed, history=hist)
        save_policy(policy_path(rid), "dqn", {}, state=pol.state_dict(), meta=meta)
    elif method == "lnac":
        env = _train_env(family, P, cfg, B, seed, artifacts=artifacts)
        pol = train_lnac(env, sampler, iterations=iters, seed=seed, history=hist)
        save_policy(policy_path(rid), "ln", {"d_obs": env.OBS_DIM}, state=pol.actor.state_dict(), meta=meta)

    # ------------------------------------------------------------ evolution strategies / PPO + ES hybrid
    elif method in EVO_METHODS:
        from brace.exp.common import load_policy
        from brace.policy.es import ESResidualPolicy, PPOBase, score_policy, train_es
        from brace.policy.networks import PriorNet
        ec = {"B": 6144, "pop": 32, "sigma": 0.05, "lr": 0.01, "rho": 10.0, "episodes": 400000, "n_snap": 5,
              "kappa_interact": True, "bin_ranks": True, "b_es": cfg["policy"]["b_pi"], **ov.get("es", {})}
        env = _train_env(family, P, cfg, ec["B"], seed, artifacts=artifacts)
        spec = {"base": "prior", "prior_path": str(CKPT / "prior.pt"), "b_es": ec["b_es"], "d_obs": env.OBS_DIM,
                "n_actions": env.n_actions}
        rl, algo = EVO_METHODS[method]
        if rl is not None:
            base_rid = ov.get("base_rid", "ac_cal@qrr_s0" if rl == "ac_cal" else run_id_of(rl, family, seed))
            assert policy_path(base_rid).exists(), f"hybrid needs the trained base policy {base_rid} first"
            if rl == "ac_cal":                        # stage D: Almgren-Chriss schedule base
                from brace.policy.es import ACBase
                base = ACBase(load_policy(policy_path(base_rid), dev))
                spec.update({"base": "ac", "base_rid": base_rid})
            elif rl == "ddqn_place":                    # stage B: double-DQN base (standardised Q-values)
                from brace.policy.es import DQNBase
                base = DQNBase(load_policy(policy_path(base_rid), dev))
                spec.update({"base": "dqn", "base_rid": base_rid})
            else:
                base = PPOBase(load_policy(policy_path(base_rid), dev, greedy=True).ac)
                spec.update({"base": "ppo", "base_rid": base_rid})
                if rl == "a2c":
                    spec["base_kind"] = "a2c"
        else:
            prior = PriorNet(env.OBS_DIM, env.n_actions).to(dev)
            prior.load_state_dict(torch.load(CKPT / "prior.pt", map_location=dev)["state"])
            prior.eval()
            from brace.policy.es import PriorBase
            base = PriorBase(prior)
        snaps = {}
        if algo == "openai":
            theta, dual, ksc = train_es(env, base, sampler, alpha, kr["k_lo"], kr["k_hi"], b_pi=ec["b_es"], pop=ec["pop"],
                                        sigma=ec["sigma"], lr=ec["lr"], rho=ec["rho"], seed=seed, max_episodes=ec["episodes"],
                                        history=hist, snapshots=snaps, snap_episodes=ec["episodes"] // ec["n_snap"],
                                        kappa_interact=ec["kappa_interact"], bin_ranks=ec["bin_ranks"])
        else:
            from brace.policy.es import train_evo
            theta, dual, ksc = train_evo(env, base, sampler, alpha, kr["k_lo"], kr["k_hi"], algo=algo, b_pi=ec["b_es"],
                                         pop=ec["pop"], sigma=ec["sigma"], rho=ec["rho"], seed=seed, max_episodes=ec["episodes"],
                                         history=hist, snapshots=snaps, snap_episodes=ec["episodes"] // ec["n_snap"],
                                         kappa_interact=ec["kappa_interact"], bin_ranks=ec["bin_ranks"])
        meta["algo"] = algo
        # model selection among the snapshots (and theta = 0, the base policy) on the validation-period simulator
        venv = make_env(family, load_params("val", dev), cfg, cfg["data"]["train_assets"], 6144, seed=seed + 4242,
                        artifacts=artifacts)
        cands = {0: torch.zeros_like(theta), **snaps, max(list(snaps) + [1]) + 1: theta}
        sel = {}
        for ep, th in cands.items():
            pol = ESResidualPolicy(base, th, ec["b_es"], env.n_actions, dual, kscale=ksc)
            sel[ep] = score_policy(venv, pol, sampler.horizons, sampler.q_lo, sampler.q_hi, kr["k_lo"], kr["k_hi"], alpha,
                                   rho=ec["rho"])
        best = min(sel, key=lambda e: sel[e]["fitness"])
        spec["kscale"] = list(ksc) if ksc is not None else None
        meta.update({"es": ec, "selection": {str(k): v for k, v in sel.items()}, "chosen_episodes": int(best)})
        save_policy(policy_path(rid), "es_linear", spec, state={"theta": cands[best].cpu(), "dual": dual.state_dict()}, meta=meta)

    # ------------------------------------------------------------ neural PPO family
    else:
        spec = {"mode": "residual", "b_pi": cfg["policy"]["b_pi"], "belief": "switching", "critic": "history_state",
                "prior_path": str(CKPT / "prior.pt"), "hidden": cfg["policy"]["hidden"], "R": 3}
        inv_pen, dual_on, adv, mopo, epopt = 0.0, True, None, None, None
        if method in ("ppo_mv", "ppo_dr"):
            spec.update({"mode": "scratch", "belief": "none", "critic": "symmetric", "prior_path": None})
            inv_pen, dual_on = ov.get("inv_penalty", 2.0), False
        spec.update({k: ov[k] for k in ("mode", "b_pi", "belief", "critic", "hidden", "memoryless", "no_deep") if k in ov})
        if spec["mode"] == "scratch":
            spec["prior_path"] = None
        if "inv_penalty" in ov:
            inv_pen = ov["inv_penalty"]
        if ov.get("no_constraint"):
            dual_on = False
        envs = []
        if method in ("ppo_dr",):
            for i, scl in enumerate((0.8, 1.0, 1.25)):
                envs.append(_train_env(family, P, cfg, B, seed * 10 + i, scale=scl, artifacts=artifacts))
        elif method == "stack_dr":
            # v2 (docs/DESIGN.md 2.2): domain randomisation over real market days (Peng et al. 2018; EPOpt,
            # Rajeswaran et al. 2017 with beta = 1; Macri & Lillo 2024). Two half-size environments of the training
            # family; before every rollout one of them receives the queue-reactive tables calibrated on ONE
            # training day (data/processed/day_tables_train.pt, scripts/v2_day_tables.py), drawn at random.
            day_tabs = [t.to(dev) for _, t in torch.load(DATA_PROC / "day_tables_train.pt", map_location="cpu")]
            for i in range(2):
                envs.append(_train_env(family, P, cfg, B // 2, seed * 10 + i, tables=P["tables"].clone(), artifacts=artifacts))
            gen_dr = torch.Generator().manual_seed(seed)

            def redraw(e):
                copy_tables_(e.tab, day_tabs[int(torch.randint(len(day_tabs), (1,), generator=gen_dr))])
        elif method == "a4":
            fams = ov.get("ensemble", ["qr", "hawkes", "sdhawkes", "mdqr"])
            for i, f in enumerate(fams):
                envs.append(_train_env(f, P, cfg, B // 2, seed * 10 + i))
            epopt = ov.get("epopt_beta", 0.5)
        elif method == "a3":
            ev_counts = []
            for tk in P["tables"].names:
                ev, _, _ = load_events(tk)
                c = calibrate_qr(ev, cfg["data"]["K"], cfg["data"]["n_max"], cfg["data"]["size_max"])
                ev_counts.append((c["counts"], c["time_at"]))
            base_tab = P["tables"]
            for i in range(4):
                tab_i = base_tab.clone()
                envs.append(_train_env("hawkes", P, cfg, B // 2, seed * 10 + i, tables=tab_i))
            gen = torch.Generator().manual_seed(seed)

            def redraw():
                for e in envs:
                    lam, th = _posterior_draw(base_tab, ev_counts, dev, gen)
                    e.tab.lam_qr.copy_(lam)
                    e.tab.theta.copy_(th)
            epopt = ov.get("epopt_beta", 0.5)
        else:
            fam = family if method in ("stack", "a2c") else "qrr"
            kw = {}
            if family == "qrr_agentflag":
                fam, kw = "qrr", {"agent_flag": True}
            if "b_sim" in ov:
                kw["b"] = ov["b_sim"]
            env = _train_env(fam, P, cfg, B, seed, artifacts=artifacts, **kw)
            envs.append(env)
            if method in STACK_ADV:
                variant = STACK_ADV[method]
                adv = make_adversary(cfg, P, env.sim.model, variant, cfg["data"]["train_assets"], dev, seed,
                                     eps_mult=ov.get("eps_mult"), target="mean" if method == "brace_mean" else ov.get("adv_target"))
                if "adv_every" in ov:
                    adv.every = ov["adv_every"]
                if "adv_lr" in ov:
                    adv.lr = ov["adv_lr"]
                if "mu_scale" in ov:
                    adv.mu_l *= ov["mu_scale"]; adv.mu_I *= ov["mu_scale"]; adv.mu_rt *= ov["mu_scale"]
            if method == "mopo":
                mopo = _mopo_heads(cfg, P, dev)
        e0 = envs[0]
        ac = build_ac(spec, e0.OBS_DIM, e0.priv_dim, e0.n_actions, dev)
        dc = cfg["policy"]["dual"]
        if ov.get("fixed_kappa") is not None:
            dual = KappaDual(ov["fixed_kappa"], ov["fixed_kappa"], 1, alpha, dc["kp"], dc["ki"], enabled=dual_on)
        else:
            dual = KappaDual(kr["k_lo"], kr["k_hi"], dc["n_kappa_bins"], alpha, dc["kp"], dc["ki"], enabled=dual_on)
        if "dual_scale" in ov:
            dual.kp *= ov["dual_scale"]; dual.ki *= ov["dual_scale"]
        if ov.get("no_aug"):
            for e in envs:
                e.perturb = dict(e.perturb, no_aug=True)
        tcfg = cfg
        if method == "a2c":           # advantage actor-critic: one pass, 16 minibatches, no clipping (standard A2C step size)
            tcfg = copy.deepcopy(cfg)
            tcfg["policy"]["ppo"].update({"epochs": 1, "minibatches": 16, "clip": 1.0e6, "lr": 7.0e-4})
        tr = PPOTrainer(tcfg, envs, ac, sampler, dual, alpha, adversary=adv, epopt_beta=epopt, inv_penalty=inv_pen,
                        mopo=mopo, kl_coef=ov.get("kl_coef", 0.05 if spec["mode"] == "kl" else 0.0),
                        run_dir=CKPT / "runs" / rid, seed=seed)
        if method == "a3":
            orig = tr.collect

            def collect(e):
                if e is envs[0]:
                    redraw()
                return orig(e)
            tr.collect = collect
        if method == "stack_dr":
            orig_dr = tr.collect

            def collect(e):
                redraw(e)
                return orig_dr(e)
            tr.collect = collect
        n_per = ov.get("envs_per_iter", 2 if method in ("a4", "stack_dr") else (1 if method == "ppo_dr" else None))
        hist = tr.train(iters, envs_per_iter=n_per)
        spec.update({"d_obs": e0.OBS_DIM, "d_priv": e0.priv_dim, "n_actions": e0.n_actions})
        state = {"ac": ac.state_dict(), "dual": dual.state_dict()}
        meta["adversary"] = adv.state_dict() if adv is not None else None
        save_policy(policy_path(rid), "neural", spec, state=state, meta=meta)

    out = {"history": hist, "time_sec": timer(), **meta}
    save_json(out, RESULTS / "runs" / "train_hist" / f"{rid}.json")
    run_record("train", rid, cfg, "done", {**meta, "time_sec": timer(), "policy": str(policy_path(rid))})
    log.info(f"trained {rid} in {timer():.0f}s")
    return rid
