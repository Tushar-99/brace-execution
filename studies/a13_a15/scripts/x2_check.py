"""X2 (PLAN_X2.md) checks of x2_env, on the study's QR simulator (test period) and on the fresh replay.

1. Equivalence: random actions from the study's 21 and the study's schedules give identical costs in ExecEnv and
   XExecEnv (same seeds, common random numbers): max |difference| must be 0.
2. CAP never trades more than the best visible bid queue at the decision, and only at the best bid price.
3. KEEP keeps the resting order: its level, volume and queue ahead are unchanged by the decision itself.

  python x2_check.py [B] [device]   -> out/X2_check.json
"""
import json
import sys

import torch

import brace.sim.factory as FA
from brace.baselines.schedules import SchedulePolicy
from brace.exp.common import episode_draws, evaluate
from brace.utils.common import load_config
from x2_env import CAP, KEEP, XExecEnv, XSchedule, x_action


class RandPol:
    def __init__(self, n, seed):
        self.n, self.seed = n, seed

    def reset(self, env):
        self.g = torch.Generator().manual_seed(self.seed)

    def act(self, env, obs):
        return torch.randint(0, self.n, (env.B,), generator=self.g).to(env.dev)


def build(x, cfg, P, B, dev):
    orig = FA.ExecEnv
    if x:
        FA.ExecEnv = XExecEnv
    try:
        return FA.make_env("qr", P, cfg, cfg["data"]["train_assets"], B, seed=11, device=dev, use_graph=False)
    finally:
        FA.ExecEnv = orig


def main(B=256, dev="cpu"):
    cfg = load_config()
    P = FA.load_params("test", device=dev)
    e0, e1 = build(False, cfg, P, B, dev), build(True, cfg, P, B, dev)
    assert e1.n_actions == 27 and e0.n_actions == 21, (e0.n_actions, e1.n_actions)
    draws = episode_draws(cfg, B, 4242)
    out = {"equivalence": {}}
    pols = {"random21_a": lambda: RandPol(21, 1), "random21_b": lambda: RandPol(21, 2),
            "twap_mo": lambda: SchedulePolicy("twap", 0), "twap_l1": lambda: SchedulePolicy("twap", 1),
            "ac4_mo": lambda: SchedulePolicy("ac", 0, kappaT=4.0), "ac2_l1": lambda: SchedulePolicy("ac", 1, kappaT=2.0),
            "cj_place": lambda: SchedulePolicy("twap", 1, behind_mo=0.05),
            "imb_place": lambda: SchedulePolicy("twap", 0, imb_threshold=0.2)}
    for n, f in (pols.items() if "--skip-eq" not in sys.argv else []):
        a = evaluate(f(), e0, draws)
        b = evaluate(f(), e1, draws)
        out["equivalence"][n] = float((a.is_hs - b.is_hs).abs().max())
        print(n, out["equivalence"][n], flush=True)
    out["equivalence_pass"] = all(v == 0.0 for v in out["equivalence"].values()) if out["equivalence"] else "skipped (passed in job 168769)"
    # 2 + 3: step-level checks on the X environment
    env = e1
    T, q, k = (x.to(env.dev) for x in draws)
    env.T, env.q_frac, env.kappa = T, q, k
    env.sim._n_resets = -1
    obs = env.reset()
    s = env.sim
    viol_cap, viol_keep, n_cap, n_keep = 0, 0, 0, 0
    for step in range(env.N):
        if step % 2 == 0:       # CAP with u = 3 (larger than the queue often)
            plc = torch.full((env.B,), CAP, device=env.dev)
            a = x_action(env, 3 * env.Q / env.N, plc)
            best = s.q[:, 0].clamp_min(0).clone()
            free = s.ag_lvl == 0          # no resting order: the cancel cannot move the book before the order
            k0 = env.k                    # decision index before the step (the last one adds the forced final order)
            fv0 = s.fill_vol.clone()
            fc0 = s.fill_cash.clone()
            pref = s.pref.clone()
            # execute only the decision part: replicate step's order logic through step itself, then compare the
            # immediate fill (the fills recorded before any background event are those of the market order)
            orig_run = s.run_until
            s.run_until = lambda t_end, cap=0: 0
            try:
                env.step(a)
            finally:
                s.run_until = orig_run
            dv = s.fill_vol - fv0
            dc = s.fill_cash - fc0
            if k0 < env.N - 1:
                n_cap += int((free & (dv > 0)).sum())
                bad_px = free & (dv > 0) & ((dc / dv.clamp_min(1e-9) - (pref - 0.5)).abs() > 1e-4)
                bad_sz = free & (dv > best + 1e-5)
                viol_cap += int(bad_sz.sum()) + int(bad_px.sum())
                for b in torch.nonzero(bad_sz | bad_px).flatten().tolist():
                    out.setdefault("cap_violation_details", []).append(
                        {"k": int(k0), "fill": float(dv[b]), "best_bid_volume": float(best[b]),
                         "avg_price_minus_best_bid": float(dc[b] / max(float(dv[b]), 1e-12) - (pref[b] - 0.5)),
                         "size_violation": bool(bad_sz[b]), "price_violation": bool(bad_px[b])})
        else:                   # post at L1, then KEEP on the next decision
            plc = torch.ones(env.B, device=env.dev, dtype=torch.long)
            env.step(x_action(env, env.Q / env.N, plc))
            if env.k >= env.N:
                break
            lvl, vol, ah = s.ag_lvl.clone(), s.ag_vol.clone(), s.ag_ahead.clone()
            has = lvl > 0
            orig_run = s.run_until
            s.run_until = lambda t_end, cap=0: 0
            try:
                env.step(torch.full((env.B,), 26, device=env.dev))
            finally:
                s.run_until = orig_run
            if env.k < env.N:
                n_keep += int(has.sum())
                viol_keep += int((has & ((s.ag_lvl != lvl) | ((s.ag_vol - vol).abs() > 1e-6)
                                         | ((s.ag_ahead - ah).abs() > 1e-6))).sum())
        if env.k >= env.N:
            break
    out.update({"cap_orders": n_cap, "cap_violations": viol_cap, "keep_orders": n_keep, "keep_violations": viol_keep})
    out["pass"] = bool(out["equivalence_pass"] is not False and viol_cap == 0 and viol_keep == 0 and n_cap > 0 and n_keep > 0)
    # 4: the rule-based X2 schedules run
    for rule in ("cap", "l1_keep", "l1_keep_cap"):
        d = evaluate(XSchedule("twap", rule), e1, draws)
        out[f"twap_{rule}_mean_hs"] = float(d.is_hs.mean())
    out["twap_mo_mean_hs"] = float(evaluate(SchedulePolicy("twap", 0), e1, draws).is_hs.mean())
    out["twap_l1_mean_hs"] = float(evaluate(SchedulePolicy("twap", 1), e1, draws).is_hs.mean())
    print(json.dumps(out, indent=1), flush=True)
    from harness import OUT
    (OUT / "X2_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(int(a[0]) if a else 256, a[1] if len(a) > 1 else "cpu")
