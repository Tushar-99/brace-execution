"""v4 (PLAN_V4_overlay.md): BRACE's SNES correction on top of the strongest schedule of each setting.

  BRACE_ROOT=brace_v3/roots/cpu_main python train_overlay.py xa SEED   -> MMM + SNES (3-level QR simulator)
  BRACE_ROOT=brace_v3/roots/w1c      python train_overlay.py xb SEED   -> TWAP + SNES (real 10-level book replay)
  BRACE_ROOT=brace_v3/roots/w1c      python train_overlay.py xbcheck   -> the TWAP base (AC kT = 0.01, theta = 0) on dv_val
                                                                         must equal TWAP's stored dv_val costs
Correction and search are BRACE + SNES's (ppo_snes@qr): ESResidualPolicy (b = 2, kappa interaction), SNES with population
32, 6,144 orders per generation, sigma 0.05, rho 10, bin ranks, 200,000 orders, 5 snapshots; per seed the snapshot with
the lowest validation fitness is kept, theta = 0 (the base itself) among the candidates.
xa calls brace.policy.es.train_evo unchanged (plain QR training simulator, validation-period simulator for selection).
xb uses the same SNES update and the same population fitness (brace.policy.es._population_fitness), but each generation
replays 6,144 windows of one horizon from one half of the W1c training pool (seeded by seed and generation), and the
selection scores each snapshot on dv_val with every window's own horizon.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

SNES = {"B": 6144, "pop": 32, "sigma": 0.05, "rho": 10.0, "episodes": 200000, "n_snap": 5, "kappa_interact": True,
        "bin_ranks": True, "b_es": 2.0}
ASSETS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
          "QCOM", "TSLA"]
W = Path("/wd/users/s24124/brace_v3/roots/w1c")
import os  # noqa: E402
SMOKE = os.environ.get("OVERLAY_SMOKE") == "1"      # code check only: 2 generations, small batches, "smoke_" outputs
PFX = "smoke_" if SMOKE else ""


def cpu_defaults():
    from brace.utils.common import DEVICE
    if str(DEVICE) == "cpu":
        from train_v3 import _cpu_defaults
        print(f"cpu defaults: {_cpu_defaults()} functions", flush=True)
    return DEVICE


def select(cands, score):
    sel = {int(ep): score(th) for ep, th in cands.items()}
    best = min(sel, key=lambda e: sel[e]["fitness"])
    return best, sel


# ===================================================================== xa: MMM + SNES in the QR simulator
def run_xa(seed):
    from brace.exp.common import kappa_range, save_policy, train_sampler
    from brace.policy.es import ESResidualPolicy, score_policy, train_evo
    from brace.sim.factory import load_params, make_env
    from brace.utils.common import CKPT, RESULTS, load_config, save_json, set_seed
    from brace.v3.overlay import MMMBase
    dev = cpu_defaults()
    cfg = load_config()
    set_seed(seed)
    alpha, kr, sampler = cfg["execution"]["alpha"], kappa_range(), train_sampler(cfg)
    P = load_params("train", dev)
    if SMOKE:
        SNES.update(B=1024, episodes=2048, n_snap=2)
    env = make_env("qr", P, cfg, cfg["data"]["train_assets"], SNES["B"], seed=seed)
    base = MMMBase(3.0)
    hist, snaps = [], {}
    t0 = time.time()
    theta, dual, ksc = train_evo(env, base, sampler, alpha, kr["k_lo"], kr["k_hi"], algo="snes", b_pi=SNES["b_es"],
                                 pop=SNES["pop"], sigma=SNES["sigma"], rho=SNES["rho"], seed=seed,
                                 max_episodes=SNES["episodes"], history=hist, snapshots=snaps,
                                 snap_episodes=SNES["episodes"] // SNES["n_snap"], kappa_interact=SNES["kappa_interact"],
                                 bin_ranks=SNES["bin_ranks"])
    print(f"xa seed {seed}: search {time.time() - t0:.0f} s", flush=True)
    venv = make_env("qr", load_params("val", dev), cfg, cfg["data"]["train_assets"], 640 if SMOKE else 6144,
                    seed=seed + 4242)
    cands = {0: torch.zeros_like(theta), **snaps, max(list(snaps) + [1]) + 1: theta}

    def score(th):
        pol = ESResidualPolicy(base, th, SNES["b_es"], env.n_actions, dual, kscale=ksc)
        return score_policy(venv, pol, sampler.horizons, sampler.q_lo, sampler.q_hi, kr["k_lo"], kr["k_hi"], alpha,
                            rho=SNES["rho"])
    best, sel = select(cands, score)
    rid = f"{PFX}ov_mmm_snes_s{seed}"
    spec = {"base": "mmm", "base_kT": 3.0, "b_es": SNES["b_es"], "d_obs": env.OBS_DIM, "n_actions": env.n_actions,
            "kscale": list(ksc) if ksc is not None else None}
    meta = {"method": "v4 X-A: MMM + SNES", "plan": "PLAN_V4_overlay.md", "seed": seed, "es": SNES,
            "selection": {str(k): v for k, v in sel.items()}, "chosen_episodes": int(best)}
    save_policy(CKPT / "policies" / f"{rid}.pt", "es_linear", spec,
                state={"theta": cands[best].cpu(), "dual": dual.state_dict()}, meta=meta)
    save_json({"history": hist, **meta}, RESULTS / "runs" / "train_hist" / f"{rid}.json")
    print(f"TRAINED {rid}: chosen {best} (theta=0 is 0); fitness " +
          ", ".join(f"{k}:{v['fitness']:.3f}" for k, v in sel.items()), flush=True)


# ===================================================================== xb: TWAP + SNES on the real 10-level book
def deep_env_factory():
    import harness as H
    from brace.v3.depth import make_deep_sim_class
    DeepSim = make_deep_sim_class(H.ImpactReplaySim)

    class DeepEnv(H.ExecEnv):                                   # as eval_deep.py / train_w1c.py
        def __init__(self, tab, B, asset_idx, cfg, win, deep, seed, device, half_life=0.0):
            super().__init__(tab, H.ReplayFlow(), B, asset_idx, cfg, seed=seed, device=device, use_graph=False,
                             burn_in=H.BURN_IN)
            self.sim = DeepSim(tab, B, asset_idx, win, device=device, seed=seed, use_graph=True,
                               fill_rule="registered", half_life=half_life, deep=deep)
            self.tab = self.sim.tab
            self.win_meta = win["meta"]
    return H, DeepEnv


def concat_sets(parts):
    """Concatenate W1c window sets (train_w1c.load_set outputs) into one set; episode offsets shifted."""
    wins, deeps = [p[0] for p in parts], [p[1] for p in parts]
    off = np.cumsum([0] + [len(w["t"]) for w in wins[:-1]])
    win = {k: np.concatenate([w[k] for w in wins]) for k in ("t", "j", "v", "q", "p", "q0", "meta")}
    win["start"] = np.concatenate([w["start"] + o for w, o in zip(wins, off)])
    win["end"] = np.concatenate([w["end"] + o for w, o in zip(wins, off)])
    deep = {"qd": np.concatenate([d["qd"] for d in deeps]), "q0d": np.concatenate([d["q0d"] for d in deeps])}
    assert deep["qd"].shape[0] == len(win["t"]) and len(win["start"]) == sum(len(w["start"]) for w in wins)
    return win, deep


def ac_base_policy():
    """The TWAP base: the Almgren-Chriss schedule with kT = 0.01 (market orders), saved as a schedule policy."""
    from brace.exp.common import save_policy
    from brace.utils.common import CKPT
    p = CKPT / "policies" / "ov_ac0.01.pt"
    if not p.exists():
        save_policy(p, "schedule", dict(kind="ac", placement=0, kappaT=0.01), meta={"plan": "PLAN_V4_overlay.md"})
    return p


def dv_val_env(H, DeepEnv, cfg, dev):
    from brace.v3.depth import npz_memmap  # noqa: F401  (the val set is loaded whole: 2,048 windows)
    spec = json.loads((W / "dv_val_spec.json").read_text())
    P = H.load_params(spec["params"], device=dev)
    win = H.cached_windows(cfg, spec, 2048)
    z = np.load(W / "deep" / "deepwin_dv_val_2048.npz")
    env = DeepEnv(P["tables"], 2048, H.asset_indices(P, spec["assets"], 2048, dev), cfg, win,
                  {"qd": z["qd"], "q0d": z["q0d"]}, spec["seed"], dev)
    return env, spec


def score_replay(env, pol, cfg, spec, H, k_lo, k_hi, alpha, rho, n_bins=4, seed=99):
    """score_policy on a replay set: every window's own horizon and size (the set's draws), kappa uniform over the
    v2 range (seeded); fitness = mean + rho * mean CVaR violation over n_bins budget bins."""
    from brace.policy.cvar import cvar
    T, q, _ = H._draws(cfg, env.B, spec, 18.58, env)
    g = torch.Generator().manual_seed(seed)
    k = torch.empty(env.B).uniform_(k_lo, k_hi, generator=g)
    env.sim._n_resets = -1
    env.T, env.q_frac, env.kappa = T.to(env.dev), q.to(env.dev), k.to(env.dev)
    env.reset()
    pol.reset(env)
    obs = env.obs()
    for _ in range(env.N):
        obs, _, _, _ = env.step(pol.act(env, obs))
    C, Kp = env.cost_hs.cpu().numpy(), k.numpy()
    edges = np.linspace(k_lo, k_hi, n_bins + 1)
    b = np.clip(np.digitize(Kp, edges) - 1, 0, n_bins - 1)
    cv = [cvar(C[b == i], alpha) for i in range(n_bins)]
    viol = [max(0.0, cv[i] - Kp[b == i].mean()) for i in range(n_bins)]
    return {"mean_hs": float(C.mean()), "cvar_hs": cvar(C, alpha), "cvar_by_bin": [float(x) for x in cv],
            "viol_mean": float(np.mean(viol)), "fitness": float(C.mean() + rho * np.mean(viol)), "costs": C}


def run_xbcheck():
    import pandas as pd
    from brace.exp.common import kappa_range, load_policy
    from brace.policy.cvar import KappaDual
    from brace.policy.es import ACBase, ESResidualPolicy
    from brace.utils.common import load_config
    dev = cpu_defaults()
    H, DeepEnv = deep_env_factory()
    cfg = load_config()
    kr = kappa_range()
    env, spec = dv_val_env(H, DeepEnv, cfg, dev)
    base = ACBase(load_policy(ac_base_policy(), dev))
    A = env.n_actions
    D = ESResidualPolicy.n_params(env.OBS_DIM, base.hidden, A, True)
    pol = ESResidualPolicy(base, torch.zeros(D), SNES["b_es"], A, KappaDual(kr["k_lo"], kr["k_hi"], 4, 0.95, enabled=False),
                           kscale=(0.5 * (kr["k_lo"] + kr["k_hi"]), 0.5 * (kr["k_hi"] - kr["k_lo"])))
    df = H.evaluate(pol, env, H._draws(cfg, 2048, spec, kr["k_ref"], env))
    tw = pd.read_parquet("/wd/users/s24124/brace_v3/out/W1c/dv_val/h0/run:twap@qrr_s0.parquet", columns=["is_hs"])
    d = np.abs(df.is_hs.to_numpy() - tw.is_hs.to_numpy())
    res = {"max_abs_diff_hs": float(d.max()), "n": int(len(d)), "identical_1e-4": bool(d.max() <= 1e-4)}
    print("xbcheck", res, flush=True)
    Path("/wd/users/s24124/brace_v3/out/V4").mkdir(parents=True, exist_ok=True)
    Path("/wd/users/s24124/brace_v3/out/V4/xb_base_check.json").write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["identical_1e-4"] else 3)


def run_xb(seed):
    from brace.exp.common import kappa_range, load_policy, save_policy, train_sampler
    from brace.policy.cvar import KappaDual
    from brace.policy.es import ACBase, ESResidualPolicy, _population_fitness
    from brace.utils.common import CKPT, RESULTS, load_config, save_json, set_seed
    from train_w1c import CHUNK_B, SET_B, load_set
    dev = cpu_defaults()
    H, DeepEnv = deep_env_factory()
    cfg = load_config()
    set_seed(seed)
    alpha, kr, sampler = cfg["execution"]["alpha"], kappa_range(), train_sampler(cfg)
    hs = list(sampler.horizons)                                   # [180, 360]
    if SMOKE:
        SNES.update(B=1024, episodes=2048, n_snap=2)
    PT = {m: H.load_params(f"{m}_train", device=dev) for m in ("iexw1ca", "iexw1cb")}
    aidx = H.asset_indices(PT["iexw1ca"], ASSETS, SNES["B"], dev)
    base = ACBase(load_policy(ac_base_policy(), dev))
    k_lo, k_hi, rho, n_bins, pop, B = kr["k_lo"], kr["k_hi"], SNES["rho"], 4, SNES["pop"], SNES["B"]
    nsets = B // SET_B                                            # 6 sets of 1,024 windows per generation

    def gen_env(g):
        r = np.random.default_rng([seed, g, 7301])
        half = int(r.integers(2))                                 # 0: iexw1ca (chunks 0-1), 1: iexw1cb (chunks 2-3)
        hi = int(r.integers(len(hs)))                             # one horizon per generation, as the v2 sampler
        pool = [(c, j) for c in ((0, 1) if half == 0 else (2, 3)) for j in range(CHUNK_B // SET_B) if j % len(hs) == hi]
        pick = [pool[i] for i in sorted(r.choice(len(pool), nsets, replace=False))]
        win, deep = concat_sets([load_set(c, j) for c, j in pick])
        tab = PT["iexw1ca" if half == 0 else "iexw1cb"]["tables"]
        env = DeepEnv(tab, B, aidx, cfg, win, deep, seed, dev)
        env.sim._n_resets = g - 1                                 # a new random stream every generation
        return env, hs[hi], pick

    # ---- the SNES search of brace.policy.es.train_evo (algo snes), with one env per generation
    A = 21
    D = ESResidualPolicy.n_params(24, base.hidden, A, SNES["kappa_interact"])
    dual = KappaDual(k_lo, k_hi, n_bins, alpha, enabled=False)
    kscale = (0.5 * (k_lo + k_hi), 0.5 * (k_hi - k_lo))
    gen = torch.Generator().manual_seed(seed * 7919 + 17)
    mu, sd = torch.zeros(D), torch.full((D,), SNES["sigma"])
    eta_s = (3 + math.log(D)) / (5 * math.sqrt(D))
    kk_ = np.arange(1, pop + 1)
    util = np.maximum(0.0, math.log(pop / 2 + 1) - np.log(kk_))
    util = util / util.sum() - 1.0 / pop
    hist, snaps, g, t0 = [], {}, 0, time.time()
    snap_ep = SNES["episodes"] // SNES["n_snap"]
    while g * B < SNES["episodes"]:
        s = torch.randn(pop, D, generator=gen)
        cand = mu + sd * s
        t1 = time.time()
        env, T, pick = gen_env(g)
        assert env.n_actions == A and env.OBS_DIM == 24
        sampler.horizons = [T]
        u, f, viol, C, kk = _population_fitness(env, base, cand, SNES["b_es"], A, dual, kscale, sampler, alpha, k_lo,
                                                k_hi, rho, n_bins, seed, g, SNES["bin_ranks"])
        dual.update(np.tile(kk, pop), C.reshape(-1))
        order = np.argsort(u)
        w = np.empty(pop)
        w[order] = util
        w = torch.as_tensor(w, dtype=torch.float)
        mu = mu + sd * (w @ s)
        sd = sd * torch.exp(0.5 * eta_s * (w @ (s ** 2 - 1)))
        g += 1
        from brace.policy.cvar import cvar
        rec = {"gen": g, "T": T, "sets": pick, "mean_hs": float(C.mean()), "cvar_hs": cvar(C.reshape(-1), alpha),
               "fit_mean": float(f.mean()), "fit_best": float(f.min()), "viol_mean": float(viol.mean()),
               "theta_norm": float(mu.norm()), "episodes": g * B, "gen_s": time.time() - t1, "time": time.time() - t0}
        hist.append(rec)
        if (g * B) // snap_ep > ((g - 1) * B) // snap_ep:
            snaps[g * B] = mu.clone()
        print(" ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in rec.items() if a != "sets"),
              flush=True)
        del env
    theta = mu
    # ---- selection on dv_val
    venv, vspec = dv_val_env(H, DeepEnv, cfg, dev)
    cands = {0: torch.zeros_like(theta), **snaps, max(list(snaps) + [1]) + 1: theta}

    def score(th):
        pol = ESResidualPolicy(base, th, SNES["b_es"], A, dual, kscale=kscale)
        r = score_replay(venv, pol, cfg, vspec, H, k_lo, k_hi, alpha, rho)
        r.pop("costs")
        return r
    best, sel = select(cands, score)
    rid = f"{PFX}ov_twap_snes_s{seed}"
    spec = {"base": "ac", "base_rid": "ov_ac0.01", "b_es": SNES["b_es"], "d_obs": 24, "n_actions": A,
            "kscale": list(kscale)}
    meta = {"method": "v4 X-B: TWAP + SNES on the real 10-level book", "plan": "PLAN_V4_overlay.md", "seed": seed,
            "es": SNES, "selection": {str(k): v for k, v in sel.items()}, "chosen_episodes": int(best)}
    save_policy(CKPT / "policies" / f"{rid}.pt", "es_linear", spec,
                state={"theta": cands[best].cpu(), "dual": dual.state_dict()}, meta=meta)
    save_json({"history": hist, **meta}, RESULTS / "runs" / "train_hist" / f"{rid}.json")
    print(f"TRAINED {rid}: chosen {best} (theta=0 is 0); fitness " +
          ", ".join(f"{k}:{v['fitness']:.3f}" for k, v in sel.items()), flush=True)


if __name__ == "__main__":
    arm = sys.argv[1]
    if arm == "xa":
        run_xa(int(sys.argv[2]))
    elif arm == "xb":
        run_xb(int(sys.argv[2]))
    elif arm == "xbcheck":
        run_xbcheck()
    else:
        raise SystemExit(arm)
