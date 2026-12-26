"""X2 (PLAN_X2.md): two more order-placement actions, added without changing the study's code (subclasses only).

  CAP  (placement 4): a marketable limit order at the best quote, immediate-or-cancel. It fills against the best
       visible bid queue only, up to that queue's volume; the rest stays in inventory (no walk into the book).
  KEEP (placement 5, one action): keep the resting limit order with its queue position; no new order this interval.
       The study's environment cancels and re-posts every interval, so a resting order always loses its priority.
       Without a resting order, KEEP is 'wait'.

Action table: the study's 21 actions with unchanged indices (0 wait; 1 + 4 (iu - 1) + placement), then CAP for
each u of u_grid[1:] (21..25), then KEEP (26): 27 actions. A policy that never emits an index >= 21 behaves exactly
as in the study's environment (checked by x2_check.py).
Observation: the study's 24 features plus the resting order (volume / Q, level / K, share of its queue ahead): 27.
"""
import torch

from brace.sim.env import ExecEnv, action_table

CAP, KEEP = 4, 5


def x_action_table(u_grid):
    us, ps = action_table(u_grid)
    n = len(u_grid) - 1
    us = torch.cat([us, torch.tensor(u_grid[1:], dtype=us.dtype), torch.zeros(1, dtype=us.dtype)])
    ps = torch.cat([ps, torch.full((n,), CAP, dtype=ps.dtype), torch.full((1,), KEEP, dtype=ps.dtype)])
    return us, ps


def masked_cancel(s, m):
    """LOBSim.agent_cancel restricted to the episodes in m (all True: identical to agent_cancel)."""
    K = s.K
    has = (s.ag_lvl > 0) & m
    qi = (K + s.ag_lvl - 1).clamp(K, 2 * K - 1)
    cur = s.q[s.ar, qi]
    rem = torch.where(has, s.ag_vol, torch.zeros_like(s.ag_vol))
    newq = (cur - rem).clamp_min(0)
    s.q[s.ar, qi] = torch.where(m, newq, cur)
    j = 3 * K + s.ag_lvl.clamp_min(1) - 1
    s.model.observe(s.mst, s, j, rem, torch.zeros_like(rem), has, agent=True)
    z = torch.zeros_like
    s.ag_lvl = torch.where(m, z(s.ag_lvl), s.ag_lvl)
    s.ag_vol = torch.where(m, z(s.ag_vol), s.ag_vol)
    s.ag_ahead = torch.where(m, z(s.ag_ahead), s.ag_ahead)
    s._depletion(has & (qi == K) & (cur > 0) & (newq <= 0), 1)


class XMixin:
    OBS_DIM = ExecEnv.OBS_DIM + 3

    def _x_init(self):
        self.u_tab, self.p_tab = [x.to(self.dev) for x in x_action_table(self.cfg["execution"]["u_grid"])]
        self.n_actions = len(self.u_tab)

    @torch.no_grad()
    def obs(self):
        o = super().obs()
        s = self.sim
        Q = self.Q if hasattr(self, "Q") else torch.ones(self.B, device=self.dev)
        x = torch.stack([s.ag_vol / Q, s.ag_lvl.float() / self.K,
                         s.ag_ahead / (s.ag_ahead + s.ag_vol).clamp_min(1e-6)], -1)
        return torch.cat([o, x], -1)

    @torch.no_grad()
    def step(self, action):
        if isinstance(action, tuple):                      # 'split' baselines: the study's step
            return super().step(action)
        s, K = self.sim, self.K
        assert not self.perturb.get("latency_events"), "X2: latency perturbation not supported"
        fv0, fc0 = self._book_fills()
        action = action.to(self.dev).long()
        u, plc = self.u_tab[action], self.p_tab[action]
        keep = (plc == KEEP) & (s.ag_lvl > 0)
        masked_cancel(s, ~keep)
        capv = self.cap * self.exp_epoch_vol * (1.0 + (self.k == self.N - 1))
        slice_ = self.Q / self.N
        child = torch.minimum(u * slice_, s.ag_inv.clamp_min(0))
        child = torch.minimum(child, capv)
        child = torch.where(plc == CAP, torch.minimum(child, s.q[:, 0].clamp_min(0)), child)
        child = torch.where(plc == KEEP, torch.zeros_like(child), child)
        is_mo = ((plc == 0) | (plc == CAP)) & (child > 0)
        is_lim = (plc >= 1) & (plc <= K) & (child > 0)
        s.agent_market(child, is_mo)
        s.agent_limit(child, plc.clamp(1, K), is_lim)
        self.n_mo += is_mo.float()
        self.n_lim += (is_lim | keep).float()
        s.ep_events.zero_(); s.ep_trade_vol.zero_(); s.ep_signed.zero_(); s.n_evt_kind.zero_()
        p_start = s.pref.clone()
        fv_mid, _ = self._book_fills()
        t_end = self.t0 + (self.k + 1) * self.T / self.N
        cap = int(1.5 * float((self.tab.event_rate.max() * (self.T.max() / self.N))) + 2000)
        s.run_until(t_end, cap=cap)
        if self.k == self.N - 1:
            s.agent_cancel()
            rem = s.ag_inv.clamp_min(0)
            s.agent_market(rem, rem > 1e-9)
        fv1, fc1 = self._book_fills()
        dv, dc = fv1 - fv0, fc1 - fc0
        inc_ticks = (dv * self.p0 - dc) / self.Q
        self.cost_ticks = self.cost_ticks + inc_ticks
        lim_filled = (fv1 - fv_mid)
        self.last = {"signed": s.ep_signed.clone(), "vol": s.ep_trade_vol.clone(), "events": s.ep_events.clone(),
                     "fillfrac": torch.where(child > 0, (dv / child.clamp_min(1e-6)).clamp(0, 1), torch.zeros_like(child)),
                     "dpref": (s.pref - p_start), "kinds": s.n_evt_kind.clone()}
        self.child_hist.append(child)
        self.k += 1
        done = self.k >= self.N
        return self.obs(), inc_ticks / 0.5, done, {"lim_filled": lim_filled}


class XExecEnv(XMixin, ExecEnv):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._x_init()


def x_replay_env(cfg, spec, B, half_life=None):
    """The X1 replay environment (registered, or the deep book at half_life) with the X2 actions."""
    import harness as H
    from brace.replay.replay import ReplayEnv
    P = H.load_params(spec["params"], device=H.DEVICE)
    win = H.cached_windows(cfg, spec, B)
    idx = H.asset_indices(P, spec["assets"], B, H.DEVICE)
    base = H.ImpactReplayEnv if half_life is not None else ReplayEnv
    cls = type("X" + base.__name__, (XMixin, base), {})
    kw = dict(seed=spec["seed"], device=H.DEVICE, fill_rule=spec.get("fill_rule", "registered"))
    if half_life is not None:
        kw["half_life"] = half_life
    env = cls(P["tables"], B, idx, cfg, win, **kw)
    env._x_init()
    return env


# ------------------------------------------------------------------ rule-based placement variants
def x_action(env, child, plc):
    """Nearest grid action for a child size and placement 0..3 (study), CAP or KEEP."""
    u_grid = torch.tensor(env.cfg["execution"]["u_grid"], device=env.dev)
    u = child / (env.Q / env.N)
    iu = (u.unsqueeze(-1) - u_grid).abs().argmin(-1)
    n = len(u_grid) - 1
    a_std = 1 + (iu - 1).clamp_min(0) * 4 + plc.long().clamp(0, 3)
    a_cap = 4 * n + 1 + (iu - 1).clamp_min(0)
    a = torch.where(plc == CAP, a_cap, a_std)
    a = torch.where(iu == 0, torch.zeros_like(a), a)
    return torch.where(plc == KEEP, torch.full_like(a, 4 * n + 1 + n), a)


class XSchedule:
    """TWAP or AC schedule with an X2 placement rule:
      cap        every child as a capped (best-quote, IOC) market order;
      l1_keep    child at the best ask; while that order still rests, KEEP it (priority) instead of re-posting,
                 unless the policy is behind its own schedule by more than tau of Q, then re-post the full gap;
      l1_keep_cap  as l1_keep, but when behind, cross with a capped market order instead of re-posting."""
    name = "xschedule"

    def __init__(self, kind="twap", rule="cap", kappaT=0.0, tau=0.1):
        from brace.baselines.schedules import SchedulePolicy
        self.base = SchedulePolicy(kind, 0, kappaT=kappaT)
        self.rule, self.tau = rule, tau

    def reset(self, env):
        self.base.reset(env)

    def act(self, env, obs):
        child = self.base.target_child(env)
        B = env.B
        if self.rule == "cap":
            return x_action(env, child, torch.full((B,), CAP, device=env.dev))
        s = env.sim
        sched = self.base._sched(env)
        behind = (s.ag_inv - sched) / env.Q
        resting = s.ag_lvl > 0
        plc = torch.ones(B, device=env.dev, dtype=torch.long)            # post at L1
        keep = resting & (behind <= self.tau)
        if self.rule == "l1_keep_cap":
            plc = torch.where(behind > self.tau, torch.full_like(plc, CAP), plc)
        plc = torch.where(keep, torch.full_like(plc, KEEP), plc)
        return x_action(env, child, plc)
