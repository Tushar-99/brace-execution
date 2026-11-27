"""Extra analyses: E12 Sobol indices, data for F23 (policy map), F24 (adversary map), F25 (paths),
E14 training-time accounting."""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
import torch

from brace.exp.common import episode_draws, evaluate, kappa_range, load_policy
from brace.exp.evaluation import eval_sets
from brace.exp.methods import policy_path
from brace.sim.factory import load_params, make_env, make_model
from brace.utils.common import CKPT, RESULTS, get_logger, load_json, run_record, save_json

log = get_logger("extras")
M = RESULTS / "metrics"


# ----------------------------------------------------------------------------- E12 Sobol
SOBOL_PARAMS = [("intensity_scale", 0.8, 1.2), ("theta_mult", 0.8, 1.2), ("obs_noise", 0.0, 0.15), ("latency", 0.0, 20.0)]


def _eval_point(cfg, pol, x, B, seed):
    P = load_params("val")
    tab = P["tables"].clone()
    tab.theta.mul_(x[1]).clamp_(0.05, 0.99)
    pert = {}
    if x[2] > 0:
        pert["obs_noise"] = float(x[2])
    if round(x[3]) > 0:
        pert["latency_events"] = int(round(x[3]))
    env = make_env("qrr", P, cfg, cfg["data"]["train_assets"], B, seed=seed, tables=tab, scale=float(x[0]), perturb=pert)
    draws = episode_draws(cfg, B, seed)
    return float(evaluate(pol, env, draws).is_hs.mean())


def e12_sobol(cfg, rid="brace@qrr_s0", N=8, B=512, seed=1212):
    rng = np.random.default_rng(0)
    d = len(SOBOL_PARAMS)
    lo = np.array([p[1] for p in SOBOL_PARAMS])
    hi = np.array([p[2] for p in SOBOL_PARAMS])
    A = lo + (hi - lo) * rng.random((N, d))
    Bm = lo + (hi - lo) * rng.random((N, d))
    pol = load_policy(policy_path(rid))
    fA = np.array([_eval_point(cfg, pol, x, B, seed) for x in A])
    fB = np.array([_eval_point(cfg, pol, x, B, seed) for x in Bm])
    var = np.var(np.r_[fA, fB], ddof=1)
    rows = []
    for i, (name, _, _) in enumerate(SOBOL_PARAMS):
        ABi = A.copy()
        ABi[:, i] = Bm[:, i]
        fAB = np.array([_eval_point(cfg, pol, x, B, seed) for x in ABi])
        S1 = np.mean(fB * (fAB - fA)) / var                    # Saltelli (2010)
        ST = 0.5 * np.mean((fA - fAB) ** 2) / var              # Jansen (1999)
        rows.append({"param": name, "S1": float(S1), "ST": float(ST), "lo": lo[i], "hi": hi[i]})
    pd.DataFrame(rows).to_csv(M / "e12_sobol.csv", index=False)
    save_json({"fA": fA.tolist(), "fB": fB.tolist(), "N": N, "B": B, "rid": rid}, M / "e12_sobol_raw.json")
    run_record("calls", "e12_sobol", cfg, "done", {})


# ----------------------------------------------------------------------------- F23 policy map
class Recorder:
    def __init__(self, pol, u_tab, p_tab):
        self.pol, self.u_tab, self.p_tab = pol, u_tab, p_tab
        self.rows = []

    def reset(self, env):
        self.pol.reset(env)

    def act(self, env, obs):
        a = self.pol.act(env, obs)
        self.rows.append(np.stack([1 - obs[:, 0].cpu().numpy(), obs[:, 1].cpu().numpy(),
                                   self.u_tab[a].cpu().numpy(), (self.p_tab[a] > 0).float().cpu().numpy(),
                                   env.sim.ag_inv.cpu().numpy() / env.Q.cpu().numpy()], 1))
        return a


def policy_map(cfg, rid="brace@qrr_s0", B=2048):
    spec = eval_sets(cfg)["e4"]
    from brace.exp.evaluation import make_eval_env
    env = make_eval_env(cfg, spec, B)
    pol = load_policy(policy_path(rid))
    rec = Recorder(pol, env.u_tab, env.p_tab)
    evaluate(rec, env, episode_draws(cfg, B, spec["seed"]))
    X = np.concatenate(rec.rows)
    nb = 10
    ti = np.clip((X[:, 0] * nb).astype(int), 0, nb - 1)
    ii = np.clip((X[:, 1] * nb).astype(int), 0, nb - 1)
    part = np.full((nb, nb), np.nan)
    lim = np.full((nb, nb), np.nan)
    for a in range(nb):
        for b in range(nb):
            m = (ii == a) & (ti == b)
            if m.sum() >= 10:
                part[a, b] = X[m, 2].mean()
                lim[a, b] = X[m, 3].mean()
    save_json({"participation": part.tolist(), "limit_share": lim.tolist(), "rid": rid}, RESULTS / "e23_policy_map.json")
    run_record("calls", "policy_map", cfg, "done", {})


# ----------------------------------------------------------------------------- F24 adversary map
def adversary_map(cfg, rid="brace@qrr_s0", B=256, seconds=120.0):
    a = torch.load(policy_path(rid), map_location="cuda")
    advst = a["meta"].get("adversary")
    if advst is None:
        raise RuntimeError("no adversary in artifact")
    P = load_params("train")
    model = make_model("qrr", P)
    model.Phi = advst["Phi"].cuda()
    env = make_env("qrr", P, cfg, cfg["data"]["train_assets"], B, seed=24, model=model, use_graph=False)
    s = env.sim
    s.reset()
    feats = []
    t = 0.0
    for _ in range(int(seconds)):
        t += 1.0
        for _ in range(20):
            s.step_event(torch.full((B,), t, device="cuda"))
        with torch.no_grad():
            psi = model.psi(s.mst, s)
            dl = (psi @ model.Phi)[:, 0]                   # change of the L_bid1 log-residual (pre-tanh)
        feats.append(np.stack([s.q[:, 0].cpu().numpy(), s.flow_ema.cpu().numpy(), dl.cpu().numpy()], 1))
    X = np.concatenate(feats)
    depth = np.linspace(0, np.percentile(X[:, 0], 95), 9)
    flow = np.linspace(np.percentile(X[:, 1], 2), np.percentile(X[:, 1], 98), 9)
    G = np.full((8, 8), np.nan)
    for i in range(8):
        for j in range(8):
            m = (X[:, 0] >= depth[i]) & (X[:, 0] < depth[i + 1]) & (X[:, 1] >= flow[j]) & (X[:, 1] < flow[j + 1])
            if m.sum() > 20:
                G[i, j] = X[m, 2].mean() * float(model.b)
    save_json({"delta": G.tolist(), "depth": depth.tolist(), "flow": flow.tolist(), "rid": rid}, RESULTS / "e24_adversary_map.json")
    run_record("calls", "adversary_map", cfg, "done", {})


# ----------------------------------------------------------------------------- F25 paths
def example_paths(cfg, rids=("brace@qrr_s0", "ac_cal@qrr_s0", "twap@qrr_s0"), B=512):
    spec = eval_sets(cfg)["e4"]
    from brace.exp.evaluation import make_eval_env
    env = make_eval_env(cfg, spec, B)
    draws = episode_draws(cfg, B, spec["seed"])
    paths, vol = {}, None
    for rid in rids:
        if not policy_path(rid).exists():
            continue
        pol = load_policy(policy_path(rid))
        rec = Recorder(pol, env.u_tab, env.p_tab)
        evaluate(rec, env, draws)
        inv = np.stack([r[:, 4] for r in rec.rows], 1)            # inventory after each decision
        paths[rid] = np.c_[np.ones(B), inv]
        if vol is None:
            vol = np.abs((env.sim.pref - env.p0).cpu().numpy())
    calm, stress = int(np.argmin(vol)), int(np.argmax(vol))
    from brace.exp.analysis import nice
    out = {"calm": {nice(r): paths[r][calm].tolist() for r in paths}, "stress": {nice(r): paths[r][stress].tolist() for r in paths}}
    save_json(out, RESULTS / "e25_paths.json")
    run_record("calls", "example_paths", cfg, "done", {})


# ----------------------------------------------------------------------------- E14 training time
def train_time():
    rows = []
    for f in glob.glob(str(RESULTS / "runs" / "train" / "*.json")):
        j = json.load(open(f))
        if j.get("status") == "done" and "time_sec" in j:
            rows.append({"method": j.get("method"), "family": j.get("family"), "time_sec": j["time_sec"]})
    D = pd.DataFrame(rows)
    if D.empty:
        return
    from brace.exp.analysis import NAMES
    G = D.groupby("method").time_sec.agg(["mean", "count", "sum"]).reset_index()
    G["name"] = G.method.map(lambda m: NAMES.get(m, "BRACE stack" if m == "stack" else m))
    G["gpu_hours"] = G["mean"] / 3600
    G["total_gpu_hours"] = G["sum"] / 3600
    G.to_csv(M / "e14_train_time.csv", index=False)
    return G
