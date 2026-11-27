"""Checks of the replay simulator required by prereg amendment A9b before any policy is replayed
(configs/v2_prereg.yaml): (i) with no order of the policy the replayed book equals the recorded state after every
event; (ii) market-order TWAP costs in the replay equal a direct computation from the recorded states;
(iii) diagnostic only: the share of recorded events whose recorded next state the simulator's own event rule
reproduces from the recorded state; (iv) internal: the CUDA-graph replay used for the evaluations against the
step-by-step replay. run_check -> results/v2/a9/replay_checks_<set>.json; gate -> logs/A9_REPLAY_CHECKED when every
replay set passed (i) and (ii) and (iv, market orders), else an error (the evaluation list stays shut).
"""
import json
import time

import numpy as np
import torch

from brace.baselines.schedules import SchedulePolicy
from brace.exp.common import episode_draws, evaluate
from brace.replay.replay import cached_windows, make_replay_env
from brace.utils.common import LOGS, RESULTS, run_record

OUT = RESULTS / "v2" / "a9"


class Wait:
    """Never trades before the forced final market order."""
    def reset(self, env):
        pass

    def act(self, env, obs):
        return torch.zeros(env.B, dtype=torch.long, device=env.dev)


def check_i(env, draws):
    """Every replayed state (before the forced final order) equals the recorded state after the event."""
    s = env.sim
    s.check = []
    T, q, k = (x.to(env.dev) for x in draws)
    env.T, env.q_frac, env.kappa = T, q, k
    env.reset()
    for _ in range(env.N - 1):
        env.step(torch.zeros(env.B, dtype=torch.long, device=env.dev))
    n = bad = 0
    worst = 0.0
    for p, active, qs, pref, lvl, vol in s.check:
        a = active
        if not bool(a.any()):
            continue
        dq = (qs[a] - s.R_q[p[a]]).abs().max().item()
        dp = (pref[a] - s.R_p[p[a]]).abs().max().item()
        worst = max(worst, dq, dp)
        n += int(a.sum())
        bad += int(((qs[a] - s.R_q[p[a]]).abs().amax(-1) > 1e-5).sum() + ((pref[a] - s.R_p[p[a]]).abs() > 1e-5).sum())
    s.check = None
    return {"events_checked": n, "mismatches": bad, "max_abs_diff": worst}


def direct_twap(env, win, draws):
    """Market-order TWAP cost (half-spreads) computed directly from the recorded states, independently of the
    simulator classes: at each decision the child order walks the recorded bid queues of that moment."""
    K, N = env.K, env.N
    T = draws[0].numpy().astype(np.float64)
    qf = draws[1].numpy().astype(np.float64)
    tab = env.tab
    a = env.asset.cpu().numpy()
    vd = tab.vd_units.cpu().numpy()[a]
    cap = env.cap
    out = np.zeros(env.B)
    for b in range(env.B):
        i0, i1 = int(win["start"][b]), int(win["end"][b])
        t, qq, pp = win["t"][i0:i1].astype(np.float64), win["q"][i0:i1], win["p"][i0:i1].astype(np.float64)

        def state(time):
            n = np.searchsorted(t, time, side="right") - 1
            if n < 0:
                return win["q0"][b].astype(np.float64), 0.0
            return qq[n].astype(np.float64), pp[n]

        t0 = 20.0
        _, p0 = state(t0)
        Q = max(qf[b] * vd[b], 1.0)
        inv, cash_ticks = Q, 0.0
        dt = T[b] / N
        exp_vol = vd[b] * dt / 23400.0

        def sell(x, time):
            nonlocal inv, cash_ticks
            book, pref = state(time)
            rem = x
            for lvl in range(K):
                c = min(rem, max(book[lvl], 0.0))
                cash_ticks += c * (pref - (lvl + 0.5))
                rem -= c
            cash_ticks += rem * (pref - (K + 0.5))
            inv -= x

        u_grid = np.array(env.cfg["execution"]["u_grid"], dtype=np.float64)
        for kk in range(N):
            capv = cap * exp_vol * (2.0 if kk == N - 1 else 1.0)
            want = max(inv, 0.0) / (N - kk)                         # TWAP target, mapped to the action grid
            u = u_grid[np.abs(want / (Q / N) - u_grid).argmin()]
            child = min(u * Q / N, max(inv, 0.0), capv)
            if child > 0:
                sell(child, t0 + kk * dt)
        if inv > 1e-9:
            sell(inv, t0 + T[b])                       # forced clean-up at the horizon
        out[b] = (Q * p0 - cash_ticks) / Q / 0.5
    return out


def check_iii(win, K):
    """Share of recorded events (no price move, inside the window) that the simulator's event rule reproduces."""
    from brace.sim.core import type_layout
    _, qidx, kind, side = (x.numpy() if torch.is_tensor(x) else x for x in type_layout(K))
    t, j, v, q, p = win["t"], win["j"], win["v"], win["q"], win["p"]
    n = ok = moves = 0
    for b in range(len(win["start"])):
        i0, i1 = int(win["start"][b]), int(win["end"][b])
        prev_q, prev_p = win["q0"][b].astype(np.float64), 0.0
        for i in range(i0, i1):
            if j[i] >= 0:
                if abs(p[i] - prev_p) > 1e-6:
                    moves += 1
                else:
                    pred = prev_q.copy()
                    jj = int(j[i])
                    if kind[jj] == 2:                      # market order at the first non-empty level
                        lv = pred[side[jj] * K:(side[jj] + 1) * K]
                        ne = np.nonzero(lv > 0)[0]
                        if len(ne):
                            qi = side[jj] * K + ne[0]
                            pred[qi] = max(pred[qi] - v[i], 0.0)
                    elif kind[jj] == 0:
                        pred[qidx[jj]] += v[i]
                    else:
                        pred[qidx[jj]] = max(pred[qidx[jj]] - v[i], 0.0)
                    n += 1
                    ok += bool(np.allclose(pred, q[i], atol=1e-3, rtol=1e-4))
            prev_q, prev_p = q[i].astype(np.float64), p[i]
    return {"events_without_price_move": n, "reproduced": ok, "share_reproduced": ok / max(n, 1),
            "events_with_price_move": moves}


def run_check(cfg, set_name: str, B: int = 64, assets: list | None = None):
    from brace.exp.evaluation import eval_sets
    spec = dict(eval_sets(cfg)[set_name])
    spec["name"] = f"check_{set_name}" + (f"_{'-'.join(assets)}" if assets else "")   # own window cache
    if assets:
        spec["assets"] = list(assets)
    env = make_replay_env(cfg, spec, B)
    draws = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"))
    win = cached_windows(cfg, spec, B)                                    # the env's windows, as numpy arrays
    res = {"set": set_name, "episodes": B, "assets": spec["assets"], "events": int(win["meta"][:, 2].sum())}
    res["i_state_equals_record"] = check_i(env, draws)
    env.sim.use_graph = False
    t0 = time.time(); df = evaluate(SchedulePolicy("twap", 0), env, draws); t_eager = time.time() - t0
    direct = direct_twap(env, win, draws)
    d = np.abs(df.is_hs.values - direct)
    res["ii_twap_replay_vs_direct"] = {"max_abs_diff_hs": float(d.max()), "mean_replay_hs": float(df.is_hs.mean()),
                                       "mean_direct_hs": float(direct.mean()), "n_over_1e-3": int((d > 1e-3).sum())}
    dl_e = evaluate(SchedulePolicy("twap", 1), env, draws)
    if str(env.dev).startswith("cuda"):
        env.sim.use_graph = True
        t0 = time.time(); dg = evaluate(SchedulePolicy("twap", 0), env, draws); t_graph = time.time() - t0
        dl_g = evaluate(SchedulePolicy("twap", 1), env, draws)
        res["iv_graph_vs_eager"] = {"twap_max_abs_diff_hs": float(np.abs(dg.is_hs.values - df.is_hs.values).max()),
                                    "twap_l1_mean_eager_hs": float(dl_e.is_hs.mean()),
                                    "twap_l1_mean_graph_hs": float(dl_g.is_hs.mean()),
                                    "twap_l1_max_abs_diff_hs": float(np.abs(dl_g.is_hs.values - dl_e.is_hs.values).max()),
                                    "seconds_eager": round(t_eager, 1), "seconds_graph": round(t_graph, 1)}
        iv_ok = res["iv_graph_vs_eager"]["twap_max_abs_diff_hs"] < 1e-4
    else:
        # 2026-11-19: on CPU (BRACE_DEVICE=cpu) there are no CUDA graphs and every evaluation runs the step-by-step
        # replay that (i) and (ii) test, so (iv) does not apply (it compares the GPU's graph mode with that replay)
        res["iv_graph_vs_eager"] = {"not_applicable": f"device {env.dev}: no CUDA graphs, evaluations run step by step",
                                    "twap_l1_mean_eager_hs": float(dl_e.is_hs.mean()), "seconds_eager": round(t_eager, 1)}
        iv_ok = True
    res["iii_simulator_rule_diagnostic"] = check_iii(win, cfg["data"]["K"])
    res["pass"] = bool(res["i_state_equals_record"]["mismatches"] == 0
                       and res["ii_twap_replay_vs_direct"]["n_over_1e-3"] == 0 and iv_ok)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"replay_checks_{spec['name']}.json").write_text(json.dumps(res, indent=1))
    run_record("calls", f"a9_check_{spec['name']}", cfg, "done", {"pass": res["pass"]})
    return res


def gate(cfg, sets: list, marker: str = "A9_REPLAY_CHECKED"):
    """Opens a replay evaluation list (logs/<marker>, by default A9_REPLAY_CHECKED; the forty stocks' list waits for
    A9_REPLAY_CHECKED_HO40) only if every listed set passed its checks."""
    bad = []
    for s in sets:
        f = OUT / f"replay_checks_check_{s}.json"
        if not f.exists() or not json.loads(f.read_text()).get("pass"):
            bad.append(s)
    if bad:
        raise RuntimeError(f"replay checks missing or failed: {bad}")
    (LOGS / marker).write_text(time.strftime("%F %T") + " " + " ".join(sets) + "\n")
    run_record("calls", "a9_gate" if marker == "A9_REPLAY_CHECKED" else f"a9_gate_{marker.lower()}", cfg, "done",
               {"sets": sets})
