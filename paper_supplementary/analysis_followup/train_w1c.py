"""v3 W1c (PLAN_V3_W1c.md): BRACE trained by PPO on the real 10-level book of the W1c training days
(brace.v3.depth.DeepReplaySim at h = 0, the replay of the T1 test, on days no test uses).

  python train_w1c.py ARM SEED [--iters 200] [--snap 25] [--half-life 0] [--pilot N]
  ARM ft: starts from v2 BRACE stack@qr_s<SEED> (actor-critic weights), new dual
  ARM pr: starts from the prior, as BRACE's own training (brace.exp.methods.train_method, neural PPO branch)
Everything else as v2 BRACE: the root's configs, prior and kappa range; PPO hyper-parameters, network, dual, q range,
entropy annealed over the run. Each iteration replays one set of 1,024 training windows: chunk c in 0..3, set j in
0..7 of brace_v3/roots/w1c (w1c_build.py), drawn from (seed, iteration); the horizon is the set's (3 min for even j,
6 min for odd j), q and kappa come from the v2 sampler. Chunks 0-1 come from the first half of the training days and
use its constants table, chunks 2-3 the second half's (PLAN_V3_W1c_amend1.md).
Writes $BRACE_ROOT/checkpoints/policies/w1c_<ARM>_s<SEED>_it<k>.pt every SNAP iterations (policy after k updates,
with its dual) and results/runs/train_hist/w1c_<ARM>_s<SEED>.json.
Env: BRACE_ROOT=brace_v3/roots/w1c, BRACE_DEVICE=cpu, PYTHONPATH=<v3>/src:<A13>/scripts:<v3>/scripts/v3.
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

W = Path(os.environ.get("BRACE_ROOT", "/wd/users/s24124/brace_v3/roots/w1c"))
V2_POL = Path(os.environ.get("A13_STUDY", "/wd/users/s24124/BRACE_v2/full_implementation")) / "checkpoints/policies"
ASSETS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "META", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
          "QCOM", "TSLA"]
N_CHUNK, CHUNK_B, SET_B = 4, 8192, 1024


class Stop(Exception):
    pass


def load_set(c, j):
    """Set j of training chunk c: episodes [1024 j, 1024 (j + 1)) of the chunk, read from the uncompressed npz files
    without loading the chunk (brace.v3.depth.npz_memmap)."""
    from brace.v3.depth import npz_memmap
    wp = W / "results" / "replay_windows" / f"dv_tr{c}_{CHUNK_B}.npz"
    dp = W / "deep" / f"deepwin_dv_tr{c}_{CHUNK_B}.npz"
    st, en = np.asarray(npz_memmap(wp, "start")), np.asarray(npz_memmap(wp, "end"))
    b0, b1 = j * SET_B, (j + 1) * SET_B
    r0, r1 = int(st[b0]), int(en[b1 - 1])
    win = {k: np.asarray(npz_memmap(wp, k, copy_on_write=True)[r0:r1]) for k in ("t", "j", "v", "q", "p")}
    win.update({"start": st[b0:b1] - r0, "end": en[b0:b1] - r0, "q0": np.asarray(npz_memmap(wp, "q0", copy_on_write=True)[b0:b1]),
                "meta": np.asarray(npz_memmap(wp, "meta", copy_on_write=True)[b0:b1])})
    deep = {"qd": np.asarray(npz_memmap(dp, "qd", copy_on_write=True)[r0:r1]), "q0d": np.asarray(npz_memmap(dp, "q0d", copy_on_write=True)[b0:b1])}
    assert deep["qd"].shape[0] == len(win["t"])
    return win, deep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["ft", "pr"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--snap", type=int, default=25)
    ap.add_argument("--half-life", type=float, default=0.0)
    ap.add_argument("--pilot", type=int, default=0, help="timing pilot: N iterations, nothing saved")
    ap.add_argument("--stop", type=int, default=0, help="stop after the snapshot at this iteration (the schedule of "
                    "--iters is kept: the same procedure as the dev runs, stopped early)")
    a = ap.parse_args()
    if (a.iters <= 0 or a.snap <= 0 or a.pilot < 0 or a.stop < 0 or a.stop > a.iters
            or (a.stop and a.stop != a.iters and a.stop % a.snap)):
        ap.error("Use positive iterations and snapshot spacing, and stop at a scheduled snapshot.")
    if a.pilot:
        return train(a)
    rid = f"w1c_{a.arm}_s{a.seed}"
    folder = W / "checkpoints" / "runs" / rid
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = a.stop or a.iters
        history_file = W / "results/runs/train_hist" / f"{rid}.json"
        snapshot_file = W / "checkpoints/policies" / f"{rid}_it{target}.pt"
        if history_file.exists():
            previous = json.loads(history_file.read_text())
            if previous["iters"] != a.iters or previous["half_life"] != a.half_life:
                raise ValueError(f"Training settings disagree with the existing run {rid}")
            if snapshot_file.is_file() and len(previous["history"]) >= target:
                print(f"Already trained {rid} through iteration {target}", flush=True)
                return
            if len(previous["history"]) > target:
                raise RuntimeError(f"Missing historical snapshot at iteration {target} for {rid}")
        return train(a)


def draw_set(seed, it):
    rng = np.random.default_rng([seed, it, 9101])
    return int(rng.integers(N_CHUNK)), int(rng.integers(CHUNK_B // SET_B))


def train(a):
    import harness as H
    from brace.exp.common import build_ac, save_policy, train_sampler
    from brace.policy.cvar import KappaDual
    from brace.policy.ppo import PPOTrainer
    from brace.utils.common import CKPT, RESULTS, get_logger, save_json, set_seed
    from brace.v3.depth import make_deep_sim_class
    log = get_logger("w1c")
    DeepSim = make_deep_sim_class(H.ImpactReplaySim)
    dev = H.DEVICE
    if str(dev) == "cpu":                                        # as amend 5: library defaults "cuda" -> "cpu"
        from train_v3 import _cpu_defaults
        print(f"cpu defaults: {_cpu_defaults()} functions", flush=True)
    print(f"device={dev}", flush=True)

    class DeepEnv(H.ExecEnv):                                   # as eval_deep.py
        def __init__(self, tab, B, asset_idx, cfg, win, deep, seed, device, half_life):
            super().__init__(tab, H.ReplayFlow(), B, asset_idx, cfg, seed=seed, device=device, use_graph=False,
                             burn_in=H.BURN_IN)
            self.sim = DeepSim(tab, B, asset_idx, win, device=device, seed=seed, use_graph=True,
                               fill_rule="registered", half_life=half_life, deep=deep)
            self.tab = self.sim.tab
            self.win_meta = win["meta"]

    cfg = H.load_config()
    seed = a.seed
    rid = f"w1c_{a.arm}_s{seed}"
    set_seed(seed)
    PT = {m: H.load_params(f"{m}_train", device=dev) for m in ("iexw1ca", "iexw1cb")}   # amend 1: per-half constants
    P = PT["iexw1ca"]
    aidx = H.asset_indices(P, ASSETS, SET_B, dev)
    assert all(PT[m]["tables"].names == ASSETS for m in PT)
    alpha = cfg["execution"]["alpha"]
    kr = H.kappa_range()
    sampler = train_sampler(cfg)
    hs = list(sampler.horizons)                                  # [180, 360]

    def make(c, j, sim_seed):
        win, deep = load_set(c, j)
        tab = PT["iexw1ca" if c < 2 else "iexw1cb"]["tables"]            # chunks 0-1: first half, 2-3: second
        e = DeepEnv(tab, SET_B, aidx, cfg, win, deep, sim_seed, dev, a.half_life)
        e.set_T = hs[j % len(hs)]
        e.set_id = (c, j)
        return e

    env0 = make(0, 0, seed)
    spec = {"mode": "residual", "b_pi": cfg["policy"]["b_pi"], "belief": "switching", "critic": "history_state",
            "prior_path": str(CKPT / "prior.pt"), "hidden": cfg["policy"]["hidden"], "R": 3}
    ac = build_ac(spec, env0.OBS_DIM, env0.priv_dim, env0.n_actions, dev)
    init = "prior"
    if a.arm == "ft":
        ck = torch.load(V2_POL / f"stack@qr_s{seed}.pt", map_location=dev)
        for k in ("mode", "b_pi", "belief", "critic", "hidden"):
            assert ck["spec"].get(k) == spec[k], (k, ck["spec"].get(k), spec[k])
        ac.load_state_dict(ck["state"]["ac"])
        init = f"v2 stack@qr_s{seed}"
    dc = cfg["policy"]["dual"]
    dual = KappaDual(kr["k_lo"], kr["k_hi"], dc["n_kappa_bins"], alpha, dc["kp"], dc["ki"], enabled=True)
    run_dir = None if a.pilot else CKPT / "runs" / rid
    tr = PPOTrainer(cfg, [env0], ac, sampler, dual, alpha, run_dir=run_dir, seed=seed)
    orig = tr.collect
    cur = {"env": env0}
    sets = []
    meta = {"method": "w1c", "arm": a.arm, "seed": seed, "init": init, "half_life": a.half_life, "iters": a.iters,
            "plan": "PLAN_V3_W1c.md"}

    def snapshot(k):
        if a.pilot:
            return
        p = CKPT / "policies" / f"{rid}_it{k}.pt"
        spec_s = {**spec, "d_obs": env0.OBS_DIM, "d_priv": env0.priv_dim, "n_actions": env0.n_actions}
        save_policy(p, "neural", spec_s, state={"ac": ac.state_dict(), "dual": dual.state_dict()},
                    meta={**meta, "iteration": k})
        log.info(f"snapshot {p.name}")

    def collect(_e):
        it = tr.it
        if it > 0 and it % a.snap == 0 and not (CKPT / "policies" / f"{rid}_it{it}.pt").exists():
            snapshot(it)                                         # the policy after `it` updates
        if a.stop and it >= a.stop:
            raise Stop()
        c, j = draw_set(seed, it)
        t0 = time.time()
        if cur["env"].set_id != (c, j):
            cur["env"] = None
            cur["env"] = make(c, j, seed)
        e = cur["env"]
        e.sim._n_resets = it - 1                                 # a new random stream every iteration
        tr.sampler.horizons = [e.set_T]                          # the set's horizon; q, kappa from the v2 sampler
        t1 = time.time()
        b = orig(e)
        sets.append({"it": it, "chunk": c, "set": j, "T": e.set_T, "load_s": t1 - t0, "rollout_s": time.time() - t1})
        log.info(f"it={it} set=({c},{j}) T={e.set_T:.0f} load {t1 - t0:.1f}s rollout {time.time() - t1:.1f}s")
        return b

    tr.collect = collect
    iters = a.pilot or a.iters
    try:
        hist = tr.train(iters)
        snapshot(iters)
    except Stop:
        hist = tr.history
        log.info(f"stopped at iteration {tr.it} (--stop {a.stop}, schedule of {iters} iterations)")
    if not a.pilot:
        path = RESULTS / "runs" / "train_hist" / f"{rid}.json"
        by_it = {row["it"]: row for row in json.loads(path.read_text())["sets"]} if path.is_file() else {}
        by_it.update({row["it"]: row for row in sets})
        for rec in hist:
            it = rec["it"]
            if it not in by_it:
                c, j = draw_set(seed, it)
                by_it[it] = {"it": it, "chunk": c, "set": j, "T": hs[j % len(hs)]}
        save_json({"history": hist, "sets": [by_it[r["it"]] for r in hist], **meta}, path)
    log.info(f"trained {rid}: {tr.it} iterations")
    print(f"TRAINED {rid}", flush=True)


if __name__ == "__main__":
    main()
