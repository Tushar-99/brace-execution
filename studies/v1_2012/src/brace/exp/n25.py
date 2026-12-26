"""Nasdaq 2025 study (BRACE_ROOT=../BRACE_N25, configs/n25_prereg.yaml): job lists.

Training on 8-10 Dec 2025 (validation 11 Dec); evaluation on the test day (12 Dec), on out-of-time days (15 and 18 May,
12 June 2026), on held-out stocks, on unseen simulators and under shifts and perturbations.
  python -m brace.exp.n25 lists      -> logs/jobs_n25_{t1,t2,ev}.jsonl
"""
from __future__ import annotations

import json
import sys

from brace.exp.common import kappa_range
from brace.utils.common import LOGS, load_config

S10, S5 = list(range(10)), list(range(5))
SCHEDULES = ["twap", "twap_l1", "vwap", "ac_cal", "best_expert"]
# headline: hybrid (PPO then ES) against its two components, at the same seeds
HEAD = [("ppo_es", "qr", "", S10), ("stack", "qr", "", S10), ("es", "qr", "", S10)]
ES_OV = {"es": {"episodes": 200000}}                           # evolution budget (simulated episodes)
CONTROL = [("stack", "qr", "it200", S5)]                       # PPO with the hybrid's simulation budget (200 x 1024 episodes)
OTHERS = [("stack", "qrr", "", S5), ("brace", "qrr", "", S5), ("a4", "qrr", "", S5), ("lnac", "qrr", "", S5)]
PRIMARY_SETS = ["e4", "n25_oot", "n25_heldout_test", "n25_heldout_oot"]
UNSEEN_SETS = ["e5_knn", "e5_abm", "e5_gen"]
SHIFT_SETS = ["e9_hivol", "e9_horizon", "e9_size"]
PERTURB_SETS = ["e13_base", "e13_noise0.2", "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"]


def rid(m, f, tag, s):
    return f"{m}@{f}{('_' + tag) if tag else ''}_s{s}"


def rids(groups):
    return [rid(m, f, t, s) for m, f, t, S in groups for s in S]


def sched_rids():
    return [rid(m, "qrr", "", 0) for m in SCHEDULES]


def train(m, f, s, ov=None, tag=""):
    j = {"kind": "train", "method": m, "family": f, "seed": s, "tag": tag}
    if ov:
        j["overrides"] = ov
    return j


def call(job_id, fn, **kw):
    return {"kind": "call", "module": "brace.exp.evaluation", "fn": fn, "kwargs": kw, "rid": job_id}


def lists(cfg):
    t1 = [train("stack", "qr", s) for s in S10]                               # first: the hybrid's base policies
    t1 += [train(m, "qrr", 0) for m in SCHEDULES]
    t1 += [train(m, f, s) for m, f, _, S in OTHERS for s in S]
    t1 += [train("es", "qr", s, ES_OV) for s in S10]
    t1 += [train("stack", "qr", s, {"iterations": 200}, "it200") for s in S5]
    t2 = [train("ppo_es", "qr", s, ES_OV) for s in S10]
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    head, allp = rids(HEAD) + rids(CONTROL), rids(HEAD) + rids(CONTROL) + rids(OTHERS) + sched_rids()
    ev = []
    for name in PRIMARY_SETS:
        for i in range(0, len(allp), 8):
            ev.append(call(f"eval_{name}_{i // 8}", "eval_job", set_name=name, rids=allp[i:i + 8], tag=str(i // 8)))
    for r in [rid(m, f, t, s) for m, f, t, _ in HEAD + CONTROL for s in S5]:   # kappa grid: 5 seeds of each headline group
        ev.append(call(f"eval_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=grid, tag=f"grid_{r}"))
    for name in UNSEEN_SETS + SHIFT_SETS:
        n = 2 if name == "e5_knn" else 8
        for i in range(0, len(allp), n):
            ev.append(call(f"eval_{name}_{i // n}", "eval_job", set_name=name, rids=allp[i:i + n], tag=str(i // n)))
    for name in PERTURB_SETS:
        hp = head + sched_rids()
        for i in range(0, len(hp), 8):
            ev.append(call(f"eval_{name}_{i // 8}", "eval_job", set_name=name, rids=hp[i:i + 8], tag=str(i // 8)))
    slow = ("eval_e5_knn", "eval_e8_grid")
    ev.sort(key=lambda j: not j["rid"].startswith(slow))
    return {"t1": t1, "t2": t2, "ev": ev}


if __name__ == "__main__":
    cfg = load_config()
    if sys.argv[1] == "lists":
        LOGS.mkdir(parents=True, exist_ok=True)
        for k, J in lists(cfg).items():
            with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
                f.write("\n".join(json.dumps(j) for j in J) + "\n")
            print(k, len(J), "jobs")


# ============================================================================= method search (configs/n25_search.yaml)
SEARCH_DRL = [("a2c", "qr", "", S5), ("ddqn_place", "qr", "", S5), ("lnac", "qr", "", S5)]
SEARCH_EVO = [("cma", "qr", "", S5), ("cem", "qr", "", S5), ("ga", "qr", "", S5)]
SEARCH_COMBO = [("ppo_cma", "qr", "", S5), ("ppo_cem", "qr", "", S5), ("ppo_ga", "qr", "", S5)]
SEARCH_A2C_COMBO = [("a2c_es", "qr", "", S5)]
SEARCH_NEW = SEARCH_DRL + SEARCH_EVO + SEARCH_COMBO + SEARCH_A2C_COMBO
SELECT_SET = "e12_val"


def search_lists(cfg):
    t3 = [train(m, f, s) for m, f, _, S in [("a2c", "qr", "", S5), ("lnac", "qr", "", S5), ("ddqn_place", "qr", "", S5)] for s in S]
    t3 += [train(m, f, s, ES_OV) for m, f, _, S in SEARCH_EVO + SEARCH_COMBO for s in S]
    t4 = [train(m, f, s, ES_OV) for m, f, _, S in SEARCH_A2C_COMBO for s in S]
    new = rids(SEARCH_NEW)
    core = rids(HEAD) + rids(CONTROL) + rids(OTHERS) + sched_rids()
    ev2 = []
    for i in range(0, len(core + new), 8):                     # selection set: every candidate on the validation day
        ch = (core + new)[i:i + 8]
        ev2.append(call(f"eval_{SELECT_SET}_{i // 8}", "eval_job", set_name=SELECT_SET, rids=ch, tag=f"s{i // 8}"))
    for name in PRIMARY_SETS + UNSEEN_SETS + SHIFT_SETS:
        n = 2 if name == "e5_knn" else 8
        for i in range(0, len(new), n):
            ev2.append(call(f"eval2_{name}_{i // n}", "eval_job", set_name=name, rids=new[i:i + n], tag=f"x{i // n}"))
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    for r in [rid(m, f, t, s) for m, f, t, _ in SEARCH_NEW for s in (0, 1, 2)]:      # last: risk-budget grid, 3 seeds
        ev2.append(call(f"eval_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=grid, tag=f"grid_{r}"))
    ev2.sort(key=lambda j: (not j["rid"].startswith(f"eval_{SELECT_SET}"), j["rid"].startswith("eval_e8_grid"),
                            not j["rid"].startswith("eval2_e5_knn")))
    return {"t3": t3, "t4": t4, "ev2": ev2}


if __name__ == "__main__" and sys.argv[1] == "search_lists":
    cfg = load_config()
    for k, J in search_lists(cfg).items():
        with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(j) for j in J) + "\n")
        print(k, len(J), "jobs")


def dgx_lists(cfg):
    """Part 2 on another machine (different GPU model): the part-1 candidates PPO, OpenAI-ES and PPO + OpenAI-ES are
    evaluated again there on every set part 2 reads, so that all part-2 comparisons use one kind of GPU."""
    head = rids(HEAD)
    ev2x = []
    for name in PRIMARY_SETS + UNSEEN_SETS + SHIFT_SETS:
        n = 2 if name == "e5_knn" else 8
        for i in range(0, len(head), n):
            ev2x.append(call(f"evx_{name}_{i // n}", "eval_job", set_name=name, rids=head[i:i + n], tag=f"y{i // n}"))
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    for r in [rid(m, f, t, s) for m, f, t, _ in HEAD for s in (0, 1, 2)]:
        ev2x.append(call(f"evx_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=grid, tag=f"gridx_{r}"))
    ev2x.sort(key=lambda j: not j["rid"].startswith("evx_e5_knn"))
    return {"ev2x": ev2x}


if __name__ == "__main__" and sys.argv[1] == "dgx_lists":
    cfg = load_config()
    for k, J in dgx_lists(cfg).items():
        with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(j) for j in J) + "\n")
        print(k, len(J), "jobs")


# ---- stage B (configs/n25_search.yaml, stage_b): the rest of the deep-RL x evolution grid, ARS and SNES
STAGE_B_GP = [(m, "qr", "", S5) for m in ("a2c_cma", "a2c_cem")]         # trained on the cluster GP100 nodes (existing code paths)

STAGE_B_DGX = [(m, "qr", "", S5) for m in ("a2c_ga", "a2c_ars", "a2c_snes", "ppo_ars", "ppo_snes", "ars", "snes", "dqn_es",
                                           "dqn_cma", "dqn_cem", "dqn_ga", "dqn_ars", "dqn_snes")]   # the B200 (MPS)
STAGE_B = STAGE_B_GP + STAGE_B_DGX


def stage_b_lists(cfg):
    t5_gp = [train(m, f, s, ES_OV) for m, f, _, S in STAGE_B_GP for s in S]
    t5_dgx = [train(m, f, s, ES_OV) for m, f, _, S in STAGE_B_DGX for s in S]
    new = rids(STAGE_B)
    ev3 = []
    for name in [SELECT_SET] + PRIMARY_SETS:                     # selection set first, then the 4 primary sets
        for i in range(0, len(new), 8):
            ev3.append(call(f"ev3_{name}_{i // 8}", "eval_job", set_name=name, rids=new[i:i + 8], tag=f"b{i // 8}"))
    return {"t5_all": t5_gp + t5_dgx, "t5_gp": t5_gp, "t5_dgx": t5_dgx, "ev3": ev3}


if __name__ == "__main__" and sys.argv[1] == "stage_b_lists":
    cfg = load_config()
    for k, J in stage_b_lists(cfg).items():
        with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(j) for j in J) + "\n")
        print(k, len(J), "jobs")


# ---- stage C (configs/n25_search.yaml, stage_c): part-1 methods as candidates, OpenAI-ES on the robust part-1 bases
def stage_c_lists(cfg):
    ov = lambda s, base=None: {**ES_OV, **({"base_rid": base} if base else {})}
    t6_gp = [train("ppo_es", "qrr", s, ov(s)) for s in S5] + [train("brace_es", "qrr", s, ov(s)) for s in S5]
    t6_dgx = [train("ppo_es", "qr", s, ov(s, f"stack@qr_it200_s{s}"), "it200") for s in S5] + \
             [train("a4_es", "qrr", s, ov(s)) for s in S5]
    new = [rid("ppo_es", "qrr", "", s) for s in S5] + [rid("brace_es", "qrr", "", s) for s in S5] + \
          [rid("ppo_es", "qr", "it200", s) for s in S5] + [rid("a4_es", "qrr", "", s) for s in S5]
    old = rids(CONTROL) + rids(OTHERS) + sched_rids()              # part-1 methods: e12_val already in ev2
    ev4 = [call(f"ev4_{SELECT_SET}_{i // 8}", "eval_job", set_name=SELECT_SET, rids=new[i:i + 8], tag=f"c{i // 8}")
           for i in range(0, len(new), 8)]
    for name in PRIMARY_SETS:
        allr = new + old
        ev4 += [call(f"ev4_{name}_{i // 8}", "eval_job", set_name=name, rids=allr[i:i + 8], tag=f"c{i // 8}")
                for i in range(0, len(allr), 8)]
    return {"t6_gp": t6_gp, "t6_dgx": t6_dgx, "ev4": ev4}


if __name__ == "__main__" and sys.argv[1] == "stage_c_lists":
    cfg = load_config()
    for k, J in stage_c_lists(cfg).items():
        with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(j) for j in J) + "\n")
        print(k, len(J), "jobs")


# ---- stage D (configs/n25_search.yaml, stage_d): corrections on Almgren-Chriss, A11, seed ensembles, budget-aware AC,
# fresh confirmation stocks, stress and risk-budget evidence for the best candidates
STAGE_D_EVO = [(m, "qr", "", S5) for m in ("ac_es", "ac_cma", "ac_cem", "ac_ga")]
STAGE_D_A11 = [("a11", "qr", "", S5)]
STAGE_D_SINGLE = [("ens_a2c_ga", "qr", "", [0]), ("ens_ppo_cma", "qr", "", [0]), ("ens_ppo_es_qrr", "qrr", "", [0]),
                  ("ac_budget", "qrr", "", [0])]
STAGE_D = STAGE_D_EVO + STAGE_D_A11 + STAGE_D_SINGLE
# the 10 best stage-C candidates by validation score (report Table 8, ranks 1-10)
TOP10_C = [("ac_cal", "qrr", "", [0]), ("best_expert", "qrr", "", [0]), ("a2c_ga", "qr", "", S5), ("ppo_cma", "qr", "", S5),
           ("ppo_es", "qrr", "", S5), ("a2c_cma", "qr", "", S5), ("snes", "qr", "", S5), ("a2c_cem", "qr", "", S5),
           ("es", "qr", "", S10), ("a4", "qrr", "", S5)]
STRESS_SETS = ["e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size", "e13_base", "e13_noise0.2", "e13_lat50",
               "e13_missing", "e13_scale0.8", "e13_scale1.2"]


def all_candidates_abc():
    stage_c_new = [("ppo_es", "qrr", "", S5), ("brace_es", "qrr", "", S5), ("ppo_es", "qr", "it200", S5), ("a4_es", "qrr", "", S5)]
    out = rids(HEAD) + rids(CONTROL) + rids(OTHERS) + sched_rids() + rids(SEARCH_NEW) + rids(STAGE_B) + rids(stage_c_new)
    return list(dict.fromkeys(out))


def stage_d_lists(cfg):
    ES = ES_OV
    t7 = [train(m, f, s) for m, f, _, S in STAGE_D_SINGLE + STAGE_D_A11 for s in S]       # quick ones first
    t7 += [train(m, f, s, ES) for m, f, _, S in STAGE_D_EVO for s in S]
    new = rids(STAGE_D)
    ev5 = [call(f"ev5_{SELECT_SET}_{i // 8}", "eval_job", set_name=SELECT_SET, rids=new[i:i + 8], tag=f"d{i // 8}")
           for i in range(0, len(new), 8)]
    for name in PRIMARY_SETS:
        ev5 += [call(f"ev5_{name}_{i // 8}", "eval_job", set_name=name, rids=new[i:i + 8], tag=f"d{i // 8}")
                for i in range(0, len(new), 8)]
    # decisive: every candidate on the fresh stocks (stage A-C candidates and stage-D candidates in separate chunks)
    abc = all_candidates_abc()
    evf = [call(f"evf_n25_fresh_test_{i // 8}", "eval_job", set_name="n25_fresh_test", rids=abc[i:i + 8], tag=f"f{i // 8}")
           for i in range(0, len(abc), 8)]
    evf_d = [call(f"evf_n25_fresh_test_d{i // 8}", "eval_job", set_name="n25_fresh_test", rids=new[i:i + 8], tag=f"fd{i // 8}")
             for i in range(0, len(new), 8)]
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    ppo = [("stack", "qr", "", S10)]
    out = {}
    for key, groups, pre in (("evd", TOP10_C + ppo, "evd"), ("evd_d", STAGE_D, "evdd")):   # existing / stage-D policies
        g3 = [rid(m, f, t, s) for m, f, t, S in groups for s in S[:3]]
        L = [call(f"{pre}_e8_grid_{r}", "eval_job", set_name="d_e8", rids=[r], kappas=grid, tag=f"gridd_{r}") for r in g3]
        st = list(dict.fromkeys(rids(groups)))
        for name in STRESS_SETS:
            n = 2 if name == "e5_knn" else 8
            L += [call(f"{pre}_{name}_{i // n}", "eval_job", set_name=f"d_{name}", rids=st[i:i + n], tag=f"{pre}{i // n}")
                  for i in range(0, len(st), n)]
        L.sort(key=lambda j: not j["rid"].startswith(f"{pre}_e5_knn"))
        out[key] = L
    t7e = [j for j in t7 if j["method"].startswith("ens_")]
    return {"t7": t7, "t7e": t7e, "ev5": ev5, "evf": evf, "evf_d": evf_d, **out}


if __name__ == "__main__" and sys.argv[1] == "stage_d_lists":
    cfg = load_config()
    for k, J in stage_d_lists(cfg).items():
        with open(LOGS / f"jobs_n25_{k}.jsonl", "w") as f:
            f.write("\n".join(json.dumps(j) for j in J) + "\n")
        print(k, len(J), "jobs")
