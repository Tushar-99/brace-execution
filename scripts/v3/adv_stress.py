"""v3 W2a (PLAN_V3_amend3.md): a test-time worst-case adversary against frozen policies, in the training simulator.

  python adv_stress.py POLICY EPS_MULT      -> $V3_OUT/W2a/<POLICY>__eps<EPS_MULT>.json
POLICY: twap:0 | ac:<kT> | mmm:<kT> | run:<rid> (v2 study) | main:<rid> (v3 root_main) | w6:<rid> (v3 root_w6).
The v2 adversary of BRACE ("revised" variant: likelihood, impact and round-trip constraints; budget eps x EPS_MULT) is
optimised against the frozen policy for U = 20 Adam steps (as many as in BRACE training); the policy is never updated.
The policy is then evaluated on 2,048 episodes (fixed draws, kappa = k_ref) in the perturbed and in the unperturbed
QR-R simulator with common random numbers.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

U, B_EVAL, SEED = 20, 2048, 4242


def load(name):
    from brace.baselines.schedules import SchedulePolicy
    from brace.exp.common import load_policy
    from brace.v3.baselines import MMM
    kind, arg = name.split(":", 1)
    if kind == "twap":
        return SchedulePolicy("twap", 0)
    if kind == "ac":
        return SchedulePolicy("ac", 0, kappaT=float(arg))
    if kind == "mmm":
        return MMM(float(arg))
    home = {"run": os.environ["V2_CKPT"], "main": os.environ["V3_MAIN_CKPT"], "w6": os.environ["V3_W6_CKPT"]}[kind]
    return load_policy(Path(home) / "policies" / f"{arg}.pt", dev="cuda", greedy=True)


class Frozen:
    def __init__(self, pol, sampler):
        self.pol, self.sampler = pol, sampler

    def eval_policy(self):
        return self.pol


def run(env, pol, T, q, k):
    env.sim._n_resets = -1                          # common random numbers for both evaluations
    env.T, env.q_frac, env.kappa = T, q, k
    obs = env.reset()
    pol.reset(env)
    for _ in range(env.N):
        obs, _, _, _ = env.step(pol.act(env, obs))
    return env.cost_hs.detach().double().cpu().numpy()


def cvar95(x):
    k = max(1, int(np.ceil(0.05 * len(x))))
    return float(np.sort(x)[-k:].mean())


def main(name, m):
    from brace.exp.common import kappa_range, train_sampler
    from brace.exp.methods import _train_env, make_adversary
    from brace.sim.env import ExecEnv
    from brace.sim.factory import asset_indices, load_params
    from brace.utils.common import load_config, set_seed
    out = Path(os.environ["V3_OUT"]) / "W2a"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{name.replace(':', '_')}__eps{m:g}.json"
    if f.exists():
        return
    cfg = load_config()
    set_seed(SEED)
    P = load_params("train", "cuda")
    model = _train_env("qrr", P, cfg, 64, SEED).sim.model
    adv = make_adversary(cfg, P, model, "revised", cfg["data"]["train_assets"], "cuda", SEED, eps_mult=m)
    sampler = train_sampler(cfg)
    pol = load(name)
    fz = Frozen(pol, sampler)
    hist = []
    for u in range(U):
        adv.update(fz, u)
        hist.append({k: (float(v) if np.isscalar(v) else None) for k, v in adv.last_stats.items()})
    ev = ExecEnv(P["tables"], model, B_EVAL, asset_indices(P, cfg["data"]["train_assets"], B_EVAL, "cuda"), cfg,
                 seed=SEED + 7, device="cuda")
    torch.manual_seed(777)
    T, q, k = sampler.sample(B_EVAL, ev.dev)
    k = torch.full_like(k, kappa_range()["k_ref"])
    phi = adv.Phi.clone()
    c_adv = run(ev, pol, T, q, k)
    adv.Phi.zero_()
    c_clean = run(ev, pol, T, q, k)
    adv.Phi.copy_(phi)
    res = {"policy": name, "eps_mult": m, "updates": U, "clean": {"mean": float(c_clean.mean()), "cvar95": cvar95(c_clean)},
           "adversarial": {"mean": float(c_adv.mean()), "cvar95": cvar95(c_adv)}, "phi_norm": float(phi.norm()),
           "history": hist}
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(f)
    print(json.dumps({k: res[k] for k in ("policy", "eps_mult", "clean", "adversarial", "phi_norm")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
