"""Development tuning of the evolution-strategies trainer (second follow-up, before its pre-registration).

Training simulator and training-period parameters only; development seed 100 (never used for a reported run).
Each configuration trains for the same number of simulated episodes; snapshots of the search centre are
scored greedily on fresh training-simulator episodes (env seed 4242), next to the prior (theta = 0) and the
existing PPO policy stack@<family>_s0.   python scripts/es_dev_tune.py qr 200000
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brace.exp.common import kappa_range, load_policy, train_sampler          # noqa: E402
from brace.exp.methods import policy_path                                     # noqa: E402
from brace.policy.cvar import cvar                                            # noqa: E402
from brace.policy.es import ESResidualPolicy, train_es                        # noqa: E402
from brace.policy.networks import PriorNet                                    # noqa: E402
from brace.sim.factory import load_params, make_env                           # noqa: E402
from brace.utils.common import CKPT, RESULTS, load_config, save_json          # noqa: E402

fam, budget = sys.argv[1], int(sys.argv[2])
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
cfg = load_config()
P = load_params("train", "cuda")
kr, alpha, b_pi = kappa_range(), cfg["execution"]["alpha"], cfg["policy"]["b_pi"]
assets = cfg["data"]["train_assets"]
sampler = train_sampler(cfg)
BV = 6144
venv = make_env(fam, P, cfg, assets, BV, seed=4242)
prior = PriorNet(venv.OBS_DIM, venv.n_actions).cuda()
prior.load_state_dict(torch.load(CKPT / "prior.pt", map_location="cuda")["state"])
prior.eval()
edges = np.linspace(kr["k_lo"], kr["k_hi"], 5)


def score(pol):
    """Greedy policy on fixed fresh episodes: both horizons, kappa uniform over the range."""
    out = []
    for h in sampler.horizons:
        venv.sim._n_resets = -1 + (0 if h == sampler.horizons[0] else 1)
        g = torch.Generator().manual_seed(99)
        venv.T = torch.full((BV,), float(h), device="cuda")
        venv.q_frac = torch.exp(torch.empty(BV).uniform_(np.log(sampler.q_lo), np.log(sampler.q_hi), generator=g)).cuda()
        venv.kappa = torch.empty(BV).uniform_(kr["k_lo"], kr["k_hi"], generator=g).cuda()
        venv.reset()
        pol.reset(venv)
        obs = venv.obs()
        for _ in range(venv.N):
            obs, _, _, _ = venv.step(pol.act(venv, obs))
        out.append((venv.cost_hs.cpu().numpy(), venv.kappa.cpu().numpy()))
    C, K = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    b = np.clip(np.digitize(K, edges) - 1, 0, 3)
    cv = [cvar(C[b == i], alpha) for i in range(4)]
    viol = [max(0.0, cv[i] - K[b == i].mean()) for i in range(4)]
    return {"mean_hs": float(C.mean()), "cvar_hs": cvar(C, alpha), "cvar_by_bin": [round(x, 3) for x in cv],
            "viol_mean": float(np.mean(viol)), "bins_ok": int(sum(v == 0 for v in viol)), "fitness": float(C.mean() + 10 * np.mean(viol))}


out = {"family": fam, "budget_episodes": budget, "refs": {}, "configs": []}
A, D = venv.n_actions, ESResidualPolicy.n_params(venv.OBS_DIM, 64, venv.n_actions)
out["refs"]["prior"] = score(ESResidualPolicy(prior, torch.zeros(D), b_pi, A))
pp = policy_path(f"stack@{fam}_s0")
if pp.exists():
    out["refs"][f"ppo_stack@{fam}_s0"] = score(load_policy(pp, greedy=True))
print("refs", json.dumps(out["refs"]), flush=True)
GRID = {"a": dict(B=6144, pop=16, sigma=0.05, lr=0.01), "b": dict(B=6144, pop=16, sigma=0.02, lr=0.005),
        "c": dict(B=6144, pop=32, sigma=0.05, lr=0.01), "d": dict(B=6144, pop=32, sigma=0.02, lr=0.005),
        "e": dict(B=12288, pop=32, sigma=0.05, lr=0.01), "f": dict(B=6144, pop=16, sigma=0.1, lr=0.02),
        "g": dict(B=6144, pop=32, sigma=0.05, lr=0.003), "h": dict(B=3072, pop=16, sigma=0.05, lr=0.01),
        # round 2: kappa interaction (W = W0 + kt W1), and a milder constraint weight
        "ka": dict(B=6144, pop=16, sigma=0.05, lr=0.01, ki=True), "kc": dict(B=6144, pop=32, sigma=0.05, lr=0.01, ki=True),
        "kf": dict(B=6144, pop=16, sigma=0.1, lr=0.02, ki=True), "kr": dict(B=6144, pop=16, sigma=0.05, lr=0.01, ki=True, rho=3.0),
        # round 4: ranks inside each kappa bin; and the cost-only end of the frontier (rho = 0)
        "b1": dict(B=6144, pop=32, sigma=0.05, lr=0.01, ki=True, br=True), "b2": dict(B=6144, pop=32, sigma=0.05, lr=0.01, br=True),
        "b3": dict(B=6144, pop=32, sigma=0.1, lr=0.02, ki=True, br=True), "m0": dict(B=6144, pop=32, sigma=0.05, lr=0.01, rho=0.0),
        # round 5, hybrid: ES correction on top of the trained PPO policy stack@<family>_s0 (base="ppo")
        "h1": dict(B=6144, pop=32, sigma=0.05, lr=0.01, ki=True, br=True, base="ppo"),
        "h2": dict(B=6144, pop=32, sigma=0.05, lr=0.01, base="ppo"),
        "h3": dict(B=6144, pop=32, sigma=0.05, lr=0.01, ki=True, br=True, base="ppo", b_es=1.0)}
for name, c in GRID.items():
    if only and name not in only:
        continue
    env = make_env(fam, P, cfg, assets, c["B"], seed=100)
    base = prior
    if c.get("base") == "ppo":
        from brace.policy.es import PPOBase
        base = PPOBase(load_policy(pp, greedy=True).ac)
    bb = c.get("b_es", b_pi)
    hist, snaps = [], {}
    t0 = time.time()
    theta, dual, ksc = train_es(env, base, sampler, alpha, kr["k_lo"], kr["k_hi"], b_pi=bb, pop=c["pop"], sigma=c["sigma"],
                                lr=c["lr"], seed=100, max_episodes=budget, history=hist, snapshots=snaps,
                                snap_episodes=budget // 5, kappa_interact=c.get("ki", False), rho=c.get("rho", 10.0),
                                bin_ranks=c.get("br", False))
    rec = {"name": name, **c, "train_sec": time.time() - t0, "gens": len(hist), "curve": []}
    for ep, th in snaps.items():
        rec["curve"].append({"episodes": ep, **score(ESResidualPolicy(base, th, bb, A, dual, kscale=ksc))})
    rec["final"] = score(ESResidualPolicy(base, theta, bb, A, dual, kscale=ksc))
    out["configs"].append(rec)
    print(name, c, f"{rec['train_sec']:.0f}s", json.dumps(rec["curve"]), flush=True)
    del env
    torch.cuda.empty_cache()
    save_json(out, RESULTS / "followup2" / f"es_dev_tune_{fam}{'_' + sys.argv[3].replace(',', '') if only else ''}.json")
print("ES_DEV_DONE", flush=True)
