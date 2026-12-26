"""Special evaluations: E7 belief tracking around regime switches; E6 action divergence from the prior;
E13 post-hoc adversary exploitability; E14 compute scaling."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from brace.exp.common import episode_draws, evaluate, kappa_range, load_policy
from brace.exp.evaluation import EP_DIR, eval_sets, make_eval_env
from brace.exp.methods import make_adversary, policy_path
from brace.policy.ppo import NeuralPolicy
from brace.sim.factory import load_params, make_env, make_model
from brace.utils.common import CKPT, RESULTS, get_logger, run_record, save_json

log = get_logger("special_eval")


# ----------------------------------------------------------------------------- E7
def e07_eval(cfg, rids: list, B: int = 2048, out_name: str = "e7"):
    spec = eval_sets(cfg)["e7"]
    env = make_eval_env(cfg, spec, B)
    out = EP_DIR / out_name
    out.mkdir(parents=True, exist_ok=True)
    kr = kappa_range()
    for rid in rids:
        f = out / f"{rid}_trace.npz"
        if f.exists() or not policy_path(rid).exists():
            continue
        pol = load_policy(policy_path(rid), greedy=True)
        draws = episode_draws(cfg, B, spec["seed"], kappa=kr["k_ref"])
        env.sim._n_resets = -1
        env.T, env.q_frac, env.kappa = (x.to(env.dev) for x in draws)
        obs = env.reset()
        pol.reset(env)
        Z, BEL, ORC, COST, SW = [], [], [], [], []
        for k in range(env.N):
            Z.append(env.sim.mst["z"].cpu().numpy())
            ORC.append(env.sim.mst["belief"].cpu().numpy())
            sw0 = env.sim.mst["switches"].clone()
            a = pol.act(env, obs)
            b = pol.last_belief
            BEL.append(b.cpu().numpy() if b is not None else np.zeros((B, 0)))
            obs, cost, _, _ = env.step(a)
            COST.append(cost.cpu().numpy())
            SW.append((env.sim.mst["switches"] - sw0).cpu().numpy())
        np.savez_compressed(f, z=np.stack(Z, 1), belief=np.stack(BEL, 1), oracle=np.stack(ORC, 1),
                            cost=np.stack(COST, 1), switches=np.stack(SW, 1), total=env.cost_hs.cpu().numpy(),
                            asset=env.asset.cpu().numpy())
        log.info(f"E7 trace {rid}: mean_hs={env.cost_hs.mean():.3f}")
    run_record("calls", "e07_eval" if out_name == "e7" else f"e07_eval_{out_name}", cfg, "done", {})


# ----------------------------------------------------------------------------- E6 prior cross-entropy
class PriorCE:
    """Wraps any policy; accumulates -log pi0(a_taken) under the frozen behaviour prior."""
    def __init__(self, pol):
        from brace.exp.sim_experiments import _prior_as_policy
        from brace.policy.networks import PriorNet
        a = torch.load(CKPT / "prior.pt", map_location="cuda")
        self.net = PriorNet(a["spec"]["d_obs"], a["spec"]["n_actions"]).cuda()
        self.net.load_state_dict(a["state"])
        self.net.eval()
        self.pol = pol

    def reset(self, env):
        self.pol.reset(env)
        self.obs = []
        self.ce = torch.zeros(env.B, device=env.dev)
        self.n = 0

    def act(self, env, obs):
        self.obs.append(obs)
        a = self.pol.act(env, obs)
        if not isinstance(a, tuple):
            with torch.no_grad():
                lp, _ = self.net(torch.stack(self.obs, 1))
            self.ce += -lp[:, -1].gather(1, a.long().unsqueeze(1)).squeeze(1)
            self.n += 1
        return a


def e06_prior_ce(cfg, rids: list, B: int = 1024):
    rows = []
    for art in ("instant_refill", "stale_price", "deterministic_flow", "deep_fill", "clean"):
        spec = eval_sets(cfg)[f"e6_{art}"]
        env = make_eval_env(cfg, spec, B)
        draws = episode_draws(cfg, B, spec["seed"])
        for rid in rids:
            if not policy_path(rid).exists():
                continue
            w = PriorCE(load_policy(policy_path(rid), greedy=True))
            evaluate(w, env, draws)
            rows.append({"run_id": rid, "sim": art, "prior_ce": float((w.ce / max(w.n, 1)).mean())})
    pd.DataFrame(rows).to_csv(RESULTS / "e06_prior_ce.csv", index=False)
    run_record("calls", "e06_prior_ce", cfg, "done", {})


# ----------------------------------------------------------------------------- E13 post-hoc adversary
def e13_posthoc(cfg, rid: str, variant: str = "revised", updates: int = 10, seed: int = 0, out_dir: str = "e13"):
    """Train a fresh adversary against a FROZEN final policy; exploitability = cost increase.
    `seed` is the attacker seed; follow-up runs (FU2) write to RESULTS/<out_dir> with suffix _a<seed>."""
    from brace.adv.adversary import val_ll
    P = load_params("train")
    assets = cfg["data"]["train_assets"]
    pol = load_policy(policy_path(rid), greedy=True)
    model = make_model("qrr", P)
    adv = make_adversary(cfg, P, model, variant, assets, "cuda", seed)
    kr = kappa_range()
    draws = episode_draws(cfg, adv.score_env.B, seed=1300 + seed, kappa=kr["k_ref"])

    class Fixed:
        sampler = None

        def eval_policy(self):
            return pol
    hist = []
    for u in range(updates):
        adv.score_env.T, adv.score_env.q_frac, adv.score_env.kappa = (x.to("cuda") for x in draws)
        hist.append(adv.update(Fixed(), u))
    env = make_env("qrr", P, cfg, assets, 2048, seed=1313, model=model)
    d2 = episode_draws(cfg, 2048, 1313, kappa=kr["k_ref"])
    ca = evaluate(pol, env, d2)
    Phi = adv.Phi.clone()
    adv.Phi.zero_()
    cn = evaluate(pol, env, d2)
    adv.Phi.copy_(Phi)
    drop = (adv.base_ll - val_ll(adv.cache, adv.Phi, model.b, adv.n_assets)).cpu().numpy()
    res = {"run_id": rid, "variant": variant, "harm_hs": float((ca.is_hs - cn.is_hs).mean()),
           "nominal_hs": float(cn.is_hs.mean()), "adv_hs": float(ca.is_hs.mean()),
           "nominal_cvar": float(np.sort(cn.is_hs)[int(0.95 * len(cn)):].mean()),
           "adv_cvar": float(np.sort(ca.is_hs)[int(0.95 * len(ca)):].mean()),
           "ll_drop": drop.tolist(), "history": hist}
    res["attacker_seed"] = seed
    if out_dir == "e13":
        save_json(res, RESULTS / "e13" / f"posthoc_{variant}_{rid}.json")
        run_record("calls", f"e13_posthoc_{variant}_{rid}", cfg, "done", {})
    else:
        save_json(res, RESULTS / out_dir / f"posthoc_{variant}_{rid}_a{seed}.json")
        run_record("calls", f"{out_dir.replace('/', '_')}_posthoc_{variant}_{rid}_a{seed}", cfg, "done", {})
    return res


# ----------------------------------------------------------------------------- E14
def e14(cfg):
    P = load_params("train")
    rows = []
    for fam in ("qr", "qrr", "hawkes", "mdqr", "gen", "knn", "abm"):
        for B in (256, 1024, 4096, 8192):
            env = make_env(fam, P, cfg, cfg["data"]["train_assets"], B, seed=1)
            s = env.sim
            s.reset()
            s.run_until(torch.full((B,), 5.0, device="cuda"), cap=100000)        # includes graph capture
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            e0 = s.ep_events.sum().item()
            st0 = s.n_steps
            t0 = time.time()
            s.run_until(s.t + 30.0, cap=200000)
            torch.cuda.synchronize()
            el = time.time() - t0
            rows.append({"family": fam, "B": B, "events_per_sec": (s.ep_events.sum().item() - e0) / el,
                         "ms_per_step": 1e3 * el / max(1, s.n_steps - st0),
                         "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20})
            log.info(f"E14 {rows[-1]}")
            del env, s
            torch.cuda.empty_cache()
    # residual size scaling (random-initialised residual nets of different widths)
    from brace.sim.models import QRRModel, ResidualNet
    K = P["tables"].K
    for H in (16, 32, 64, 128):
        net = ResidualNet(4 * K + 2, K, len(P["tables"].names), hidden=H).cuda().eval()
        env = make_env("qrr", P, cfg, cfg["data"]["train_assets"], 1024, seed=1, model=QRRModel(net, b=1.0))
        s = env.sim
        s.reset()
        s.run_until(torch.full((1024,), 5.0, device="cuda"), cap=100000)
        torch.cuda.synchronize()
        e0, st0, t0 = s.ep_events.sum().item(), s.n_steps, time.time()
        s.run_until(s.t + 30.0, cap=200000)
        torch.cuda.synchronize()
        el = time.time() - t0
        rows.append({"family": f"qrr_h{H}", "B": 1024, "events_per_sec": (s.ep_events.sum().item() - e0) / el,
                     "ms_per_step": 1e3 * el / max(1, s.n_steps - st0), "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20})
    pd.DataFrame(rows).to_csv(RESULTS / "e14_scaling.csv", index=False)
    run_record("calls", "e14", cfg, "done", {})
