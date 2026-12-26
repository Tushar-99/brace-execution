"""A13 harness (PLAN.md): replay evaluations that mirror brace.exp.evaluation.eval_job, plus
  * logging of the inventory path (E2): fraction of Q held after every decision interval (before the forced order),
  * schedules sold by continuous market orders (AC-cont, compressed TWAP, trajectory clones; E1, E2),
  * the impact / deep-book replay (E4): ImpactReplaySim.
Import only after BRACE_ROOT, PYTHONPATH, BRACE_DEVICE are set (paths are fixed at import in brace.utils.common).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from brace.baselines.schedules import SchedulePolicy, ac_trajectory  # noqa: E402
from brace.exp.common import evaluate, kappa_range, load_policy  # noqa: E402
from brace.exp.evaluation import _draws, eval_sets, make_eval_env  # noqa: E402
from brace.replay.replay import BURN_IN, ReplayFlow, ReplaySim, cached_windows  # noqa: E402
from brace.sim.env import ExecEnv  # noqa: E402
from brace.sim.factory import asset_indices, load_params  # noqa: E402
from brace.utils.common import DEVICE, load_config  # noqa: E402

F = Path(os.environ.get("A13_STUDY", "/wd/users/s24124/BRACE_v2/full_implementation"))   # study results root
STUDY_CKPT = F / "checkpoints"
STUDY_EP = F / "results" / "episodes"
A13 = Path(os.environ.get("A13_HOME", "/wd/users/s24124/BRACE_v2/review_A13"))
OUT = Path(os.environ.get("A13_OUT", str(A13 / "out")))
TRAIN_CKPT = Path(os.environ.get("A13_TRAIN_CKPT", str(A13 / "roots" / "train" / "checkpoints")))
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
TOL = 1e-4                       # gate tolerance, hs per order (PLAN.md)


# ------------------------------------------------------------------ schedules sold by continuous market orders
class TrajectoryPolicy:
    """Deterministic holdings path x[b, k] (fraction of Q held after decision k, k = 0..N), sold by continuous market
    orders through ExecEnv's 'split' action (the environment applies the participation cap and the inventory)."""
    name = "trajectory"

    def __init__(self, holdings_fn):
        self.holdings_fn = holdings_fn

    def reset(self, env):
        self.x = self.holdings_fn(env).to(env.dev).float()

    def act(self, env, obs):
        inv = env.sim.ag_inv.clamp_min(0)
        child = (inv - self.x[:, env.k + 1] * env.Q).clamp_min(0)
        z = torch.zeros_like(child)
        return ("split", child, z, torch.ones_like(child))


def ac_cont(kT):
    return TrajectoryPolicy(lambda env: ac_trajectory(env.N, torch.full((env.B,), float(kT), device=env.dev)))


def ctwap(k):
    def h(env):
        j = torch.arange(env.N + 1, device=env.dev).float()
        return (1.0 - j / float(k)).clamp_min(0.0).expand(env.B, -1).clone()
    return TrajectoryPolicy(h)


def clone_from(holds: np.ndarray, groups: np.ndarray):
    """Clone of a logged run on the same windows: holds [B, N] = fraction held after each interval; groups [B] =
    group label (horizon T, or stock x T). The clone holds the group's mean path; what it still holds after the last
    decision goes to the forced final order, as for the policy."""
    B, N = holds.shape
    x = np.ones((B, N + 1), np.float32)
    for g in np.unique(groups):
        m = groups == g
        x[m, 1:] = holds[m].mean(0)
    xt = torch.as_tensor(x)
    return TrajectoryPolicy(lambda env: xt)


# ------------------------------------------------------------------ E4: replay with persistent impact and a deep book
class ImpactReplaySim(ReplaySim):
    """Only the policy's market orders change. They walk the visible bid levels and then extrapolated levels whose size
    is the episode window's mean visible bid level size (policy-independent), at prices pref - (i + 0.5); the policy's
    executed volume D is replenished with half-life h (0: instantly = registered replay; inf: not within the episode),
    and every market order first skips the D units that are still missing. Book, price and resting orders are as
    recorded (stated limitation). Feature updates (trade volume, flow EMA) follow LOBSim.agent_market for the visible
    levels, so at h = 0 an order inside the visible book is priced and observed exactly as in the registered replay."""

    def __init__(self, *a, half_life=0.0, extra_levels=400, **kw):
        super().__init__(*a, **kw)
        self.half_life = float(half_life)
        self.E = int(extra_levels)
        K = self.K
        st, en = self.R_start, self.R_end
        qb = self.R_q[:, :K].clamp_min(0).mean(-1).double()
        cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=qb.device), qb.cumsum(0)])
        n = (en - st).clamp_min(1)
        self.lvl_size = ((cs[en.clamp(max=len(cs) - 1)] - cs[st.clamp(max=len(cs) - 1)]) / n).float().clamp_min(1e-3)
        self.D = torch.zeros(self.B, device=self.dev)
        self.tD = torch.zeros(self.B, device=self.dev)
        self.n_orders = 0
        self.n_deep = 0

    def reset(self):
        super().reset()
        self.D = torch.zeros(self.B, device=self.dev)
        self.tD = self.t.clone()
        return self

    def agent_market(self, size, mask, max_walk=12):
        K, B = self.K, self.B
        rem = torch.where(mask, size, torch.zeros_like(size)).clamp_min(0)
        if self.half_life <= 0:
            D = torch.zeros_like(rem)
        elif math.isinf(self.half_life):
            D = self.D
        else:
            D = self.D * torch.pow(torch.tensor(0.5, device=self.dev), (self.t - self.tD).clamp_min(0) / self.half_life)
        vis = self.q[:, :K].clamp_min(0)
        sizes = torch.cat([vis, self.lvl_size.unsqueeze(1).expand(B, self.E)], 1)
        price = self.pref.unsqueeze(1) - (torch.arange(K + self.E, device=self.dev).float() + 0.5)
        cum = sizes.cumsum(1)
        prev = cum - sizes
        lo, hi = D.unsqueeze(1), (D + rem).unsqueeze(1)
        fill = (torch.minimum(cum, hi) - torch.maximum(prev, lo)).clamp_min(0)
        filled = fill.sum(1)
        over = (rem - filled).clamp_min(0)
        cash = (fill * price).sum(1) + over * price[:, -1]
        exe = filled + over
        act_any = mask & (rem > 1e-9)
        self.n_orders += int(act_any.sum())
        self.n_deep += int((act_any & ((D + rem) > vis.sum(1) + 1e-9)).sum())
        self.fill_vol = self.fill_vol + exe
        self.fill_cash = self.fill_cash + cash
        self.ag_inv = self.ag_inv - exe
        for i in range(K):                                  # visible levels in book order, as LOBSim.agent_market
            c = fill[:, i]
            a = c > 0
            self.ep_trade_vol = self.ep_trade_vol + c
            self.ep_signed = self.ep_signed - c
            self.flow_ema = torch.where(a, 0.9 * self.flow_ema - 0.1 * c, self.flow_ema)
            self.tsl_trade = torch.where(a, torch.zeros_like(self.tsl_trade), self.tsl_trade)
        moved = exe > 0
        self.D = torch.where(moved, D + exe, self.D)
        self.tD = torch.where(moved, self.t, self.tD)


class ImpactReplayEnv(ExecEnv):
    def __init__(self, tab, B, asset_idx, cfg, win, seed=0, device="cpu", use_graph=True, fill_rule="registered",
                 half_life=0.0, **kw):
        super().__init__(tab, ReplayFlow(), B, asset_idx, cfg, seed=seed, device=device, use_graph=False,
                         burn_in=BURN_IN, **kw)
        self.sim = ImpactReplaySim(tab, B, asset_idx, win, device=device, seed=seed, use_graph=use_graph,
                                   fill_rule=fill_rule, half_life=half_life)
        self.tab = self.sim.tab
        self.win_meta = win["meta"]


def make_env(cfg, spec, B, half_life=None):
    """The study's environment (half_life None) or the E4 impact replay of the same windows and draws."""
    if half_life is None or not spec.get("replay"):
        return make_eval_env(cfg, spec, B)
    P = load_params(spec["params"], device=DEVICE)
    win = cached_windows(cfg, spec, B)
    return ImpactReplayEnv(P["tables"], B, asset_indices(P, spec["assets"], B, DEVICE), cfg, win, seed=spec["seed"],
                           device=DEVICE, fill_rule=spec.get("fill_rule", "registered"), half_life=half_life)


# ------------------------------------------------------------------ logged evaluation (same draws as evaluate)
def evaluate_logged(policy, env, draws):
    sim = env.sim
    rec = []
    orig = sim.run_until

    def wrapped(t_end, cap=0):
        r = orig(t_end, cap=cap)
        rec.append(sim.ag_inv.detach().clone())
        return r

    sim.run_until = wrapped
    try:
        df = evaluate(policy, env, draws)
    finally:
        del sim.run_until
    Q = env.Q.unsqueeze(1)
    hold = (torch.stack(rec[1:], 1) / Q).cpu().numpy().astype(np.float32)
    child = (torch.stack(env.child_hist, 1) / Q).cpu().numpy().astype(np.float32)
    df["hold"] = list(hold)
    df["child"] = list(child)
    return df


def policy_from(name: str, out_dir: Path | None = None):
    """run:<rid> (study policy) | trun:<rid> (A13-trained) | ac:<kT> | aclo:<kT> | acc:<kT> | ctwap:<k> |
    cloneG:<rid> | cloneA:<rid> (from the logged run file in out_dir)."""
    kind, arg = name.split(":", 1)
    if kind == "run":
        return load_policy(STUDY_CKPT / "policies" / f"{arg}.pt", dev=DEVICE, greedy=True)
    if kind == "trun":
        return load_policy(TRAIN_CKPT / "policies" / f"{arg}.pt", dev=DEVICE, greedy=True)
    if kind == "ac":
        return SchedulePolicy("ac", 0, kappaT=float(arg))
    if kind == "aclo":
        return SchedulePolicy("ac", 1, kappaT=float(arg), behind_mo=0.05, v2_own_schedule=True)
    if kind == "acc":
        return ac_cont(float(arg))
    if kind == "ctwap":
        return ctwap(int(arg))
    if kind in ("cloneG", "cloneA"):
        src = out_dir / f"run:{arg}.parquet"
        if not src.exists():
            src = out_dir / f"trun:{arg}.parquet"
        d = pd.read_parquet(src)
        holds = np.stack(d["hold"].values)
        T = d["T"].values.astype(int).astype(str)
        groups = T if kind == "cloneG" else (d["asset"].astype(str).values + "|" + T)
        return clone_from(holds, groups.astype(str))
    raise ValueError(name)


def stored_costs(set_name: str, rid: str):
    p = STUDY_EP / set_name / f"{rid}.parquet"
    return pd.read_parquet(p, columns=["is_hs", "asset", "T"]) if p.exists() else None
