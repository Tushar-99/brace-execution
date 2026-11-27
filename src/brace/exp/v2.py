"""BRACE v2 job lists (docs/DESIGN.md, configs/v2_prereg.yaml).

  python -m brace.exp.v2 lists   ->  logs/jobs_v2_{t1,t2,ev,ev_dgx,ev_cl,sp}.jsonl

t1: schedules (one "seed": deterministic, chosen on the training simulator) and every learned method whose base needs
    nothing else; t2: the evolution corrections that sit on a t1 policy (hybrid PPO -> ES; Almgren-Chriss -> CEM);
ev: evaluation chunks (common random numbers inside every set).
"""
from __future__ import annotations

import json
import sys

from brace.exp.common import kappa_range
from brace.utils.common import LOGS, load_config

S10, S5 = list(range(10)), list(range(5))
SCHEDULES = ["twap", "twap_l1", "vwap", "ac_cal", "best_expert", "ac_budget", "ac_lo", "ac_lo_imb"]
EVO = {"es": {"episodes": 200000}}                      # evolution budget as in BRACE_N25 (simulated episodes)
T1 = [("stack", "qr", "", S10, None),                   # PPO on the pooled training-period simulator (N25 'PPO')
      ("stack_dr", "qr", "", S10, None),                # NEW: PPO with day randomisation
      ("es", "qr", "", S5, EVO),                        # evolution strategies on the behaviour prior
      ("ddqn_place", "qr", "", S5, None),               # double DQN with order placement (stage-D observation)
      ("a4", "qrr", "", S5, None),                      # cross-simulator ensemble
      ("brace", "qrr", "", S5, None)]                   # constrained-adversary BRACE (the original method)
T2 = [("ppo_es", "qr", "", S5, EVO),                    # N25 headline hybrid: PPO, then ES correction
      ("ac_cem", "qr", "", S5, EVO)]                    # stage-D best learned: Almgren-Chriss + CEM correction
PRIMARY = ["v2_test", "v2_oot", "v2_heldout_test", "v2_heldout_oot"]
UNSEEN = ["e5_knn", "e5_abm", "e5_gen"]
SHIFTS = ["e9_hivol", "e9_horizon", "e9_size"]
PERTURB = ["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"]
HEADLINE = ["stack", "stack_dr", "ppo_es", "es"]       # risk-budget grid and perturbation sets
MARKET_SETS = ["v2_untouched_test", "v2_untouched_oot", "v2_iex_test", "v2_iex_oot", "v2_chix_test",
               "v2_crypto_test"]                         # extra markets (evaluation only)

# ---- extension (amendment A6 of configs/v2_prereg.yaml, 2026-11-18, before any test result was seen): every other
# method of the codebase, each with the family / seeds / budget it had in the earlier BRACE studies and no new tuning,
# and standard benchmarks. Separate lists (t3a, t3b, t3c, ev3, ev3m); the pre-registered lists above are unchanged.
T3A = ([(m, "qrr", "", [0], None) for m in ("pov", "cj", "imb", "ow", "a9_kl", "a9_amb")]          # schedules
       + [(m, "qr", "", S5, None) for m in ("a2c", "a11", "lnac", "ddqn_mo")]
       + [(m, "qrr", "", S5, None) for m in ("ppo_mv", "ppo_dr", "a3", "rambo", "mopo",
                                             "brace_lik", "brace_know", "brace_mean")]           # BRACE ablations last
       + [(m, "qr", "", S5, EVO) for m in ("cma", "cem", "ga", "ars", "snes")])                  # evolution alone
T3B = ([(m, "qr", "", S5, EVO) for m in ("ppo_cma", "ppo_cem", "ppo_ga", "ppo_ars", "ppo_snes",   # on PPO (t1)
                                         "a2c_es", "a2c_cma", "a2c_cem", "a2c_ga", "a2c_ars", "a2c_snes",  # on A2C (t3a)
                                         "dqn_es", "dqn_cma", "dqn_cem", "dqn_ga", "dqn_ars", "dqn_snes",  # on DDQN (t1)
                                         "ac_es", "ac_cma", "ac_ga")]                                  # on AC (t1)
       + [(m, "qrr", "", S5, EVO) for m in ("brace_es", "a4_es")])                                    # on BRACE, A4
T3C = [("ens_a2c_ga", "qr", "", [0], None), ("ens_ppo_cma", "qr", "", [0], None)]                     # seed ensembles
# standard benchmarks: (1) the task grid of Nevmyvaka, Feng & Kearns (ICML 2006): AMZN, NVDA, QCOM; 5,000 / 10,000
# shares; 2 / 8 minutes (test-period simulators); (2) the free LOBSTER sample day (AAPL AMZN GOOG INTC MSFT,
# 2012-06-21): the study's own task distribution and the same share / horizon grid (evaluation-only simulator)
STD_SETS = ["v2_nfk_5k_2m", "v2_nfk_5k_8m", "v2_nfk_10k_2m", "v2_nfk_10k_8m"]
STD_MARKET = ["v2_lob12", "v2_lob12_5k_2m", "v2_lob12_5k_8m", "v2_lob12_10k_2m", "v2_lob12_10k_8m"]


def rid(m, f, tag, s):
    return f"{m}@{f}{('_' + tag) if tag else ''}_s{s}"


def all_rids():
    r = [rid(m, "qrr", "", 0) for m in SCHEDULES]
    for m, f, t, S, _ in T1 + T2:
        r += [rid(m, f, t, s) for s in S]
    return r


def day_sets(cfg):
    days = [d["date"] for d in cfg["data"]["days"] if d["split"] in ("test", "oot")]
    return [f"v2_dayT_{d}" for d in days] + [f"v2_dayH_{d}" for d in days]


def train(m, f, s, ov=None, tag=""):
    j = {"kind": "train", "method": m, "family": f, "seed": s, "tag": tag}
    if ov:
        j["overrides"] = ov
    return j


def call(job_id, fn, **kw):
    return {"kind": "call", "module": "brace.exp.evaluation", "fn": fn, "kwargs": kw, "rid": job_id}


def lists(cfg):
    t1 = [train(m, "qrr", 0) for m in SCHEDULES]
    for m, f, t, S, ov in T1:
        t1 += [train(m, f, s, ov, t) for s in S]
    t2 = []
    for m, f, t, S, ov in T2:
        t2 += [train(m, f, s, ov, t) for s in S]
    allp = all_rids()
    head = [r for r in allp if r.split("@")[0] in HEADLINE] + [rid(m, "qrr", "", 0) for m in SCHEDULES]
    ev = []
    for name in ["v2_val"] + PRIMARY + day_sets(cfg) + UNSEEN + SHIFTS + MARKET_SETS:
        n = 2 if name == "e5_knn" else 8
        for i in range(0, len(allp), n):
            ev.append(call(f"eval_{name}_{i // n}", "eval_job", set_name=name, rids=allp[i:i + n], tag=str(i // n)))
    for name in PERTURB:
        for i in range(0, len(head), 8):
            ev.append(call(f"eval_{name}_{i // 8}", "eval_job", set_name=name, rids=head[i:i + 8], tag=str(i // 8)))
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    for r in [x for x in allp if x.split("@")[0] in HEADLINE and int(x.rsplit("_s", 1)[1]) < 5] + [rid("ac_budget", "qrr", "", 0)]:
        ev.append(call(f"eval_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=grid, tag=f"grid_{r}"))
    ev.sort(key=lambda j: not j["rid"].startswith(("eval_e5_knn", "eval_e8_grid")))
    # simulator realism and impact (no policy needed): E1 / E2 of the original design on the v2 data, and realism by day
    sp = [{"kind": "call", "module": "brace.exp.sim_experiments", "fn": "e01", "kwargs": {}, "rid": "v2_e01"},
          {"kind": "call", "module": "brace.exp.sim_experiments", "fn": "e02", "kwargs": {}, "rid": "v2_e02"},
          {"kind": "call", "module": "brace.v2report.realism", "fn": "v2_realism_days", "kwargs": {}, "rid": "v2_realism_days"}]
    # split between the DGX B200 (training and most evaluation; no shared file system with the cluster) and the cluster
    # GTX 1080 Ti GPUs (extra-market sets, whose simulators are built on the cluster; realism / impact jobs). Evaluation
    # through brace.exp.job is bit-identical on GTX 1080 Ti and B200, so common random numbers hold across the two.
    cl = [j for j in ev if any(j["rid"].startswith(f"eval_{m}_") for m in MARKET_SETS)]
    dg = [j for j in ev if j not in cl]
    return {"t1": t1, "t2": t2, "ev": ev, "ev_dgx": dg, "ev_cl": cl, "sp": sp}


def ext_rids():
    r = []
    for m, f, t, S, _ in T3A + T3B + T3C:
        r += [rid(m, f, t, s) for s in S]
    return r


def lists_ext(cfg):
    """Extension lists (amendment A6). Evaluation order = priority: standard benchmarks for every policy, then the
    extension policies on the primary sets, perturbation / unseen / shift sets, risk-budget grids, the day sets; ev3m
    (extra markets and the LOBSTER sample day) waits for those simulators (gate V2_MARKETS_READY)."""
    tr = lambda T: [train(m, f, s, ov, t) for m, f, t, S, ov in T for s in S]
    core, ext = all_rids(), ext_rids()
    allp = core + ext
    head = set([r for r in core if r.split("@")[0] in HEADLINE] + [rid(m, "qrr", "", 0) for m in SCHEDULES])
    rest = [r for r in allp if r not in head]                 # every policy not yet on the perturbation sets
    ev3, ev3m = [], []

    def chunks(dst, name, rids):
        n = 2 if name == "e5_knn" else 8
        for i in range(0, len(rids), n):
            dst.append(call(f"eval_{name}_x{i // n}", "eval_job", set_name=name, rids=rids[i:i + n], tag=f"x{i // n}"))
    for name in STD_SETS:
        chunks(ev3, name, allp)
    for name in PRIMARY:
        chunks(ev3, name, ext)
    for name in PERTURB:
        chunks(ev3, name, rest)
    for name in ["v2_val"] + UNSEEN + SHIFTS:
        chunks(ev3, name, ext)
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    sched = set(SCHEDULES) | {m for m, f, t, S, _ in T3A if S == [0]} | {m for m, *_ in T3C}
    learned = [r for r in allp if r.split("@")[0] not in sched and r.split("@")[0] not in HEADLINE
               and int(r.rsplit("_s", 1)[1]) < 5]
    for r in learned:
        ev3.append(call(f"eval_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=grid, tag=f"grid_{r}"))
    for name in day_sets(cfg):
        chunks(ev3, name, ext)
    for name in STD_MARKET:
        chunks(ev3m, name, allp)
    for name in MARKET_SETS:
        chunks(ev3m, name, ext)
    return {"t3a": tr(T3A), "t3b": tr(T3B), "t3c": tr(T3C), "ev3": ev3, "ev3m": ev3m}


# ---- amendment A9 (configs/v2_prereg.yaml, 2026-11-19, exploratory, after the core results): every trained policy
# (all 63 methods) on the forty more held-out stocks (simulators, ev4) and on the replay of the recorded order flow
# (ev5; brace.replay). Replay sets whose data exist now come first; rp_ho40 waits for the forty stocks' events.
REPLAY_SETS = ["rp_test", "rp_oot", "rp_heldout_test", "rp_heldout_oot", "rp_untouched_test", "rp_untouched_oot",
               "rp_iex_test", "rp_iex_oot", "rp_chix_test", "rp_lob12"]
HO40_SETS = ["v2_ho40_test", "v2_ho40_oot", "rp_ho40_test", "rp_ho40_oot"]


def lists_a9(cfg):
    """ev5: replay sets whose data exist; ev4: the forty stocks, simulator and replay (gated on logs/A9_HO40_READY,
    written when their events and simulators exist). Replay jobs take 16 policies (one window load and graph capture)."""
    allp = all_rids() + ext_rids()
    ev4, ev5 = [], []

    def chunks(dst, name, n):
        for i in range(0, len(allp), n):
            dst.append(call(f"eval_{name}_x{i // n}", "eval_job", set_name=name, rids=allp[i:i + n], tag=f"x{i // n}"))
    for name in REPLAY_SETS:
        chunks(ev5, name, 16)
    for name in HO40_SETS:
        chunks(ev4, name, 16 if name.startswith("rp_") else 8)
    return {"ev4": ev4, "ev5": ev5}


if __name__ == "__main__":
    cfg = load_config()
    if sys.argv[1:] == ["lists_a9"]:
        LOGS.mkdir(parents=True, exist_ok=True)
        for k, v in lists_a9(cfg).items():
            with open(LOGS / f"jobs_v2_{k}.jsonl", "w") as f:
                for j in v:
                    f.write(json.dumps(j) + "\n")
            print(k, len(v))
    if sys.argv[1:] == ["lists_ext"]:
        LOGS.mkdir(parents=True, exist_ok=True)
        for k, v in lists_ext(cfg).items():
            with open(LOGS / f"jobs_v2_{k}.jsonl", "w") as f:
                for j in v:
                    f.write(json.dumps(j) + "\n")
            print(k, len(v))
    if sys.argv[1:] == ["lists"]:
        LOGS.mkdir(parents=True, exist_ok=True)
        for k, v in lists(cfg).items():
            with open(LOGS / f"jobs_v2_{k}.jsonl", "w") as f:
                for j in v:
                    f.write(json.dumps(j) + "\n")
            print(k, len(v))
