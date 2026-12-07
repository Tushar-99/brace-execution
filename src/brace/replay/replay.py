"""Replay of the recorded order flow (prereg amendment A9b, configs/v2_prereg.yaml).

The background order flow of an episode is the recorded event sequence of a real day, in the representation the
simulators are calibrated on (brace.data.itch / lobster events: coarse ticks of width w, K levels a side relative to
the reference price, sizes in the day's average event size). The policy trades exactly as in the simulators
(brace.sim.env.ExecEnv, same observation and actions); only the source of the background events changes:

  * every recorded event is applied with the simulator's own event rule (LOBSim._apply), which settles the policy's
    resting sell order: recorded market buys at its level fill the volume ahead first, then the order; recorded
    cancellations at its level hit the volume ahead with probability ahead / queue;
  * after every recorded event the book is set to the recorded state (plus the policy's own resting volume at its
    level) and the reference price to the recorded one; the simulator's random price dynamics are off;
  * the policy's market orders fill against the queues present at that moment and leave no trace on later states
    (no persistent price impact); an order whose price leaves the K-level window unfilled is dropped (simulator rule);
  * hidden executions and events outside the window change nothing visible (the recorded state is unchanged).
  * amendment A12 adds a second rule for the policy's resting order, opt-in per set (spec fill_rule "tt", sets rp_tt_*):
    when the recorded price moves through the order (its level falls below 1: the recorded best bid reached its price),
    the order first fills, at its own price, up to the recorded bid volume priced at or above it (trade-through); only
    the rest is dropped. Under the registered rule (default) the whole order is dropped unfilled.

Episodes: stock round-robin over the set (as brace.sim.factory.asset_indices), day uniform among the set's days,
decision start uniform in [day start + burn-in, day end - horizon]; the first `burn_in` seconds of the window are
replayed before the first decision, as the simulators burn in.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from brace.sim.core import FlowModel, LOBSim
from brace.sim.env import ExecEnv
from brace.utils.common import CODE_ROOT, DATA_PROC, DEVICE, get_logger

log = get_logger("replay")
BURN_IN = 20.0
COLS_Q = [f"q{i}" for i in range(6)]
COLS_QP = [f"qp{i}" for i in range(6)]


def events_dir(market: str) -> Path:
    """Folder of the events_<ticker>.parquet files: the main study (Nasdaq ITCH stocks) or an extra market."""
    if market in ("main", "untouched"):
        return DATA_PROC
    for base in (CODE_ROOT / "markets" / market, DATA_PROC.parents[1] / "markets" / market):
        p = base / "data" / "processed"
        if p.exists():
            return p
    raise FileNotFoundError(f"no events folder for market {market}")


def _read_asset(market: str, ticker: str, split: str, K: int) -> dict:
    """Recorded events of one asset in one split, as numpy arrays (time-sorted)."""
    import pyarrow.parquet as pq
    cols = ["t", "tix", "size", "aes_d", "w_d", "dpref", "pref_pre", "day"] + COLS_Q[:2 * K] + COLS_QP[:2 * K]
    tb = pq.read_table(events_dir(market) / f"events_{ticker}.parquet", columns=cols, filters=[("split", "==", split)])
    a = {c: tb.column(c).to_numpy() for c in cols}
    o = np.argsort(a["t"], kind="stable")
    if not np.all(o == np.arange(len(o))):
        a = {c: v[o] for c, v in a.items()}
    aes = a["aes_d"].astype(np.float64)
    w = a["w_d"].astype(np.float64)
    out = {"t": a["t"].astype(np.float64), "day": a["day"].astype(np.int64), "tix": a["tix"].astype(np.int64),
           # event size in the day's average event size, unclipped ('su' is clipped to the size bins of the tables)
           "v": (a["size"] / aes).astype(np.float32),
           "q_pre": np.stack([a[c] / aes for c in COLS_Q[:2 * K]], -1).astype(np.float32),
           "q_post": np.stack([a[c] / aes for c in COLS_QP[:2 * K]], -1).astype(np.float32),
           # reference price in coarse ticks (events store it in exchange ticks on the grid (k + 1/2) w)
           "pref_pre": (a["pref_pre"] / w), "pref_post": ((a["pref_pre"] + a["dpref"]) / w)}
    return out


def episode_windows(spec: dict, assets: list, B: int, T: torch.Tensor, K: int, seed: int) -> dict:
    """Recorded event windows of B episodes, concatenated (one segment per episode)."""
    rng = np.random.default_rng(seed)
    T = T.cpu().numpy().astype(np.float64)
    A = len(assets)
    seg = {k: [None] * B for k in ("t", "j", "v", "q", "p")}
    q0 = np.zeros((B, 2 * K), np.float32)
    meta = np.zeros((B, 3))                                    # day index, decision start (s), events in window
    for ai, tk in enumerate(assets):
        bs = [b for b in range(B) if b % A == ai]
        if not bs:
            continue
        ev = _read_asset(spec["market"], tk, spec["split"], K)
        days = np.unique(ev["day"])
        bounds = {d: (ev["t"][ev["day"] == d].min(), ev["t"][ev["day"] == d].max()) for d in days}
        for b in bs:
            d = days[rng.integers(len(days))]
            lo, hi = bounds[d]
            start = rng.uniform(lo + BURN_IN, hi - T[b] - 1.0)
            w0, w1 = start - BURN_IN, start + T[b] + 1.0
            i0, i1 = np.searchsorted(ev["t"], [w0, w1])
            pref0 = ev["pref_pre"][i0]
            seg["t"][b] = (ev["t"][i0:i1] - w0).astype(np.float32)
            seg["j"][b] = ev["tix"][i0:i1]
            seg["v"][b] = ev["v"][i0:i1]
            seg["q"][b] = ev["q_post"][i0:i1]
            seg["p"][b] = (ev["pref_post"][i0:i1] - pref0).astype(np.float32)
            q0[b] = ev["q_pre"][i0]
            meta[b] = (d, start, i1 - i0)
        del ev
    lens = np.array([len(x) for x in seg["t"]])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    cat = lambda k: np.concatenate(seg[k]) if lens.sum() else np.zeros(0)
    return {"t": cat("t"), "j": cat("j"), "v": cat("v"), "q": cat("q").reshape(-1, 2 * K), "p": cat("p"),
            "start": starts, "end": starts + lens, "q0": q0, "meta": meta}


class ReplayFlow(FlowModel):
    """Flow model of the replay: no rates (the events come from the record, ReplaySim.step_event); its state holds
    each episode's position in the record, so the simulator's CUDA-graph machinery (LOBSim._capture, _bind_static)
    carries it like any model state."""

    def init_state(self, sim):
        return {"ptr": sim.R_start.clone()}

    def rates(self, st, sim):
        raise RuntimeError("ReplayFlow has no rates: the replay simulator supplies recorded events")


class ReplaySim(LOBSim):
    """LOBSim whose background events are the recorded ones (see module docstring)."""

    def __init__(self, tab, B, asset_idx, win: dict, device="cuda", seed: int = 0, block: int = 64,
                 use_graph: bool = True, fill_rule: str = "registered"):
        # instant_refill (LOBSim.agent_market): the policy's market orders fill against the queues present at that
        # moment, then the book and price are restored - no persistent impact even when no recorded event follows
        super().__init__(tab, ReplayFlow(), B, asset_idx, device=device, seed=seed, use_graph=use_graph, block=block,
                         artifacts={"instant_refill": True})
        d = self.dev
        self.R_t = torch.as_tensor(win["t"], dtype=torch.float32, device=d)
        self.R_j = torch.as_tensor(win["j"], dtype=torch.long, device=d)
        self.R_v = torch.as_tensor(win["v"], dtype=torch.float32, device=d)
        self.R_q = torch.as_tensor(win["q"], dtype=torch.float32, device=d)
        self.R_p = torch.as_tensor(win["p"], dtype=torch.float32, device=d)
        self.R_start = torch.as_tensor(win["start"], dtype=torch.long, device=d)
        self.R_end = torch.as_tensor(win["end"], dtype=torch.long, device=d)
        self.R_q0 = torch.as_tensor(win["q0"], dtype=torch.float32, device=d)
        self.R_n = max(int(self.R_t.numel()), 1)
        if self.R_t.numel() == 0:                       # degenerate (no events at all): keep indexing valid
            self.R_t = torch.full((1,), 1e18, device=d)
            self.R_j = torch.full((1,), -1, dtype=torch.long, device=d)
            self.R_v = torch.zeros(1, device=d)
            self.R_q = torch.zeros(1, 2 * self.K, device=d)
            self.R_p = torch.zeros(1, device=d)
        self.inf = torch.full((B,), float("inf"), device=d)
        assert fill_rule in ("registered", "tt"), fill_rule
        self.fill_rule = fill_rule
        self.fast_cpu = self.dev.type == "cpu" and os.environ.get("BRACE_FAST_CPU_REPLAY") == "1"
        self.check = None                               # a list: record every replayed state (eager mode only)

    def reset(self):
        super().reset()                                 # seeds the generator (common random numbers), zeroes state
        self.q.copy_(self.R_q0)                         # ptr = R_start via ReplayFlow.init_state
        return self

    def _depletion2(self, dep_b, dep_a):
        """Price moves come from the record (step_event): the simulator's random price dynamics are off."""
        return None

    def _next(self):
        ptr = self.mst["ptr"]
        has = ptr < self.R_end
        p = torch.where(has, ptr, torch.zeros_like(ptr)).clamp(max=self.R_n - 1)
        te = torch.where(has, self.R_t[p], self.inf)
        return has, p, te

    def step_event(self, t_end):
        K = self.K
        has, p, te = self._next()
        active = has & (te <= t_end)
        j = self.R_j[p]
        valid = active & (j >= 0)
        # the simulator's event rule on the current book: settles the policy's resting order (fills, volume ahead)
        executed, qi, isM = self._apply(j.clamp_min(0), self.R_v[p], valid)
        # recorded reference price; the policy's order keeps its price, so its level shifts by the price change
        newp = self.R_p[p]
        dp = torch.round(newp - self.pref).long()
        hold = active & (self.ag_lvl > 0)
        lvl = self.ag_lvl - dp
        out = hold & ((lvl < 1) | (lvl > K))
        if self.fill_rule == "tt":                       # A12 trade-through rule (module docstring)
            thr = out & (lvl < 1)
            rq = self.R_q[p]
            nb = (1 - lvl).clamp(0, K)                   # recorded bid levels priced at or above the order
            cum = torch.cat([torch.zeros_like(rq[:, :1]), rq[:, :K].cumsum(-1)], -1)
            take = torch.where(thr, torch.minimum(self.ag_vol, cum[self.ar, nb]), torch.zeros_like(self.ag_vol))
            self._agent_fill(take, self.pref + self.ag_lvl.float() - 0.5)
        self.ag_lvl = torch.where(hold, lvl.clamp(0, K), self.ag_lvl)
        self.ag_lvl = torch.where(out, torch.zeros_like(self.ag_lvl), self.ag_lvl)
        self.ag_vol = torch.where(out, torch.zeros_like(self.ag_vol), self.ag_vol)
        self.ag_ahead = torch.where(out, torch.zeros_like(self.ag_ahead), self.ag_ahead)
        # recorded book + the policy's own resting volume; the volume ahead cannot exceed the recorded queue
        qn = self.R_q[p].clone()
        own = (self.ag_lvl > 0) & active
        oi = (K + self.ag_lvl - 1).clamp(K, 2 * K - 1)
        rec_here = qn[self.ar, oi]
        self.ag_ahead = torch.where(own, torch.minimum(self.ag_ahead, rec_here), self.ag_ahead)
        qn[self.ar, oi] = torch.where(own, rec_here + self.ag_vol, rec_here)
        self.q = torch.where(active.unsqueeze(-1), qn, self.q)
        self.pref = torch.where(active, newp, self.pref)
        if self.check is not None:
            self.check.append((p.clone(), active.clone(), self.q.clone(), self.pref.clone(), self.ag_lvl.clone(),
                               self.ag_vol.clone()))
        dt = torch.where(active, te - self.t, torch.zeros_like(self.t)).clamp_min(0)
        self.t = torch.where(active, te, self.t)
        self.tsl_trade = torch.where(isM, torch.zeros_like(dt), self.tsl_trade + dt)
        self.last_type = torch.where(valid, j, self.last_type)
        self.ep_events = self.ep_events + valid.float()
        self.mst["ptr"] = self.mst["ptr"] + active.long()

    def run_until(self, t_end, cap: int = 0):
        """Replay every recorded event up to t_end (cap ignored: the record decides the number of events)."""
        if (self.fast_cpu and self.check is None and self.fill_rule == "registered"
                and self.cancel_mode == "uniform" and self.art == {"instant_refill": True}
                and type(self).step_event is ReplaySim.step_event and type(self)._apply is LOBSim._apply
                and type(self)._depletion2 is ReplaySim._depletion2):
            from brace.replay.cpu import run_until
            return run_until(self, t_end)
        steps = 0
        graph = self.use_graph and self.check is None
        if graph:
            self._bind_static()
            self.t_end_buf.copy_(t_end)
            if self.graph is None:
                self._capture()
        while True:
            if graph:
                self.graph.replay()
            else:
                for _ in range(self.block):
                    self.step_event(t_end)
            steps += self.block
            _, _, te = self._next()
            if not bool((te <= t_end).any()):
                break
        self.n_steps += steps
        self.t = torch.maximum(self.t, t_end)
        return steps


class ReplayEnv(ExecEnv):
    """ExecEnv on a ReplaySim (same observation, actions, costs)."""

    def __init__(self, tab, B, asset_idx, cfg, win: dict, seed: int = 0, device="cuda", use_graph=True,
                 fill_rule: str = "registered", **kw):
        super().__init__(tab, ReplayFlow(), B, asset_idx, cfg, seed=seed, device=device, use_graph=False,
                         burn_in=BURN_IN, **kw)
        self.sim = ReplaySim(tab, B, asset_idx, win, device=device, seed=seed, use_graph=use_graph, fill_rule=fill_rule)
        self.tab = self.sim.tab
        self.win_meta = win["meta"]


def cached_windows(cfg: dict, spec: dict, B: int) -> dict:
    """episode_windows of a replay set, built once and cached (results/replay_windows/<set>_<B>.npz): deterministic
    in the set spec, so every job of the set (and every policy) replays the same episodes."""
    from brace.exp.common import episode_draws
    from brace.utils.common import RESULTS
    import os
    import time
    # A12: the rp_tt_* sets replay the windows of their registered twin (win_name), so both rules see the same episodes
    p = RESULTS / "replay_windows" / f"{spec.get('win_name') or spec.get('name', spec['market'] + '_' + spec['split'])}_{B}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = p.with_suffix(".lock")
    while True:
        if p.exists():
            z = np.load(p)
            return {k: z[k] for k in z.files}
        try:                                         # one builder per set; the other jobs of the set wait for it
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 3 * 3600:      # builder died: take over
                    lock.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            time.sleep(30)
    try:
        T, _, _ = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"))
        win = episode_windows(spec, spec["assets"], B, T, cfg["data"]["K"], seed=spec["seed"] + 77)
        tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
        np.savez(tmp, **win)
        tmp.replace(p)
    finally:
        lock.unlink(missing_ok=True)
    return win


def make_replay_env(cfg: dict, spec: dict, B: int, device=None, use_graph=True) -> ReplayEnv:
    """Replay environment of an evaluation set spec (evaluation.eval_sets, keys replay / market / split / params)."""
    from brace.sim.factory import asset_indices, load_params
    device = device or DEVICE                   # BRACE_DEVICE=cpu: the same replay on CPU (no CUDA graph)
    P = load_params(spec["params"], device=device)
    win = cached_windows(cfg, spec, B)
    log.info(f"replay {spec['market']}/{spec['split']}: {len(spec['assets'])} assets, {B} episodes, "
             f"{int(win['meta'][:, 2].sum())} recorded events (max {int(win['meta'][:, 2].max())} per episode)")
    return ReplayEnv(P["tables"], B, asset_indices(P, spec["assets"], B, device), cfg, win, seed=spec["seed"],
                     device=device, use_graph=use_graph, fill_rule=spec.get("fill_rule", "registered"))
