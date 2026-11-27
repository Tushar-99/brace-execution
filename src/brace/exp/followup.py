"""Follow-up study FU1-FU6 (configs/followup_prereg.yaml): job lists, small helpers, analysis.

Job lists (python -m brace.exp.followup lists):
  logs/jobs_fu_train.jsonl  training runs (any GPU)
  logs/jobs_fu_a.jsonl      runs that need no new policy (GP100 only: post-hoc attacks, adversary seeds,
                            corrected regime traces, fresh-episode evaluations of existing policies)
  logs/jobs_fu_b.jsonl      evaluations of the new policies (GP100 only; after training)
Every output goes to results/followup/ or results/episodes/fu*; the main study's files are not touched.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from brace.utils.common import RESULTS, run_record

FU = RESULTS / "followup"
M3 = ("stack", "ppo_mv", "a11")                       # detection methods (as in E6)
TRAIN_FLAWS = ("instant_refill", "stale_price")
HELD_FLAWS = ("deterministic_flow", "deep_fill")
NEW_FLAW = "queue_front"
FLAW_OV = {"instant_refill": {"instant_refill": True}, "stale_price": {"stale_price": 30.0},
           "deterministic_flow": {"deterministic_flow": True}, "deep_fill": {"deep_fill": 0.02},
           "queue_front": {"queue_front": True}}
HELDOUT = ("knn", "abm", "gen")
FU5_GROUPS = [("brace", "qrr"), ("stack", "qrr"), ("stack", "qr"), ("a4", "qrr"), ("a11", "qrr")]
FU5_NEW_SEEDS = list(range(3, 10))
FU2_POLICIES = ("brace", "stack", "a4", "a11", "ppo_dr")
E3_CONFIGS = [(v, e, "qrr") for v in ("likelihood", "knowledge", "revised") for e in (0.5, 1.0, 2.0, 4.0)] + \
             [("revised", 1.0, "qrr_unbounded"), ("none", 1.0, "qrr")]
E3_FINE = [("revised", e, "qrr") for e in (0.6, 0.7, 0.8, 0.9)]
E7_TAGS = ("bel_switching", "bel_varibad", "bel_none", "mem")


# ----------------------------------------------------------------------------- policy sets
def rid(method, family="qrr", seed=0, tag=""):
    return f"{method}@{family}{('_' + tag) if tag else ''}_s{seed}"


def det_policies():
    """(run id, own simulator, role) for the detection follow-up (FU3)."""
    P = []
    for m in M3:
        for a in TRAIN_FLAWS:
            P += [(rid(m, tag=f"art_{a}", seed=s), a, "tune") for s in (0, 1)]
        P.append((rid(m, seed=0), "clean", "tune"))
        for a in HELD_FLAWS:
            P += [(rid(m, tag=f"art_{a}", seed=s), a, "test") for s in range(5)]
        P += [(rid(m, tag=f"art_{NEW_FLAW}", seed=s), NEW_FLAW, "test") for s in range(5)]
        P += [(rid(m, seed=s), "clean", "test") for s in range(1, 5)]
    return P


def det_is_new(r):
    """Policies trained by the follow-up (all others exist from the main study)."""
    if f"art_{NEW_FLAW}" in r:
        return True
    if any(f"art_{a}" in r for a in HELD_FLAWS):
        return int(r.rsplit("_s", 1)[1]) >= 2
    if r in (rid("ppo_mv", seed=3), rid("ppo_mv", seed=4)):
        return True
    if r.startswith(("stack@qrr_s", "a11@qrr_s")):
        return int(r.rsplit("_s", 1)[1]) >= 3            # trained under FU5
    return False


# ----------------------------------------------------------------------------- job specs
def call(job_id, module, fn, **kw):
    """A call job whose completion record equals its job id (needed by the cross-host barrier)."""
    return {"kind": "call", "module": "brace.exp.followup", "fn": "run_call", "rid": job_id,
            "kwargs": {"rec": job_id, "target_module": module, "target_fn": fn, "target_kwargs": kw}}


def run_call(cfg, rec, target_module, target_fn, target_kwargs):
    getattr(importlib.import_module(target_module), target_fn)(cfg, **target_kwargs)
    run_record("calls", rec, cfg, "done", {})


def train(method, family="qrr", seed=0, overrides=None, tag="", exp=""):
    return {"kind": "train", "method": method, "family": family, "seed": seed, "overrides": overrides or {},
            "tag": tag, "exps": [exp]}


def evals(set_name, rids, chunk, label, kappas=None):
    out = []
    for i in range(0, len(rids), chunk):
        kw = {"set_name": set_name, "rids": rids[i:i + chunk], "tag": f"{label}{i // chunk}"}
        if kappas is not None:
            kw["kappas"] = kappas
        out.append(call(f"fu_eval_{set_name}_{label}{i // chunk}", "brace.exp.evaluation", "eval_job", **kw))
    return out


def train_jobs():
    J = []
    J += [train("stack", "regime", s, {"belief": "oracle"}, "bel_oracle_fx", "FU1") for s in range(3)]
    J += [train("stack", "qr", s, exp="FU5") for s in FU5_NEW_SEEDS]
    J += [train("brace", "qrr", s, {"iterations": 60}, "it60", "FU6") for s in range(3)]
    J += [train("a4", "qrr", s, exp="FU5") for s in FU5_NEW_SEEDS]
    J += [train("brace", "qrr", s, exp="FU5") for s in FU5_NEW_SEEDS]
    J += [train("stack", "qrr", s, {"iterations": 60}, "it60", "FU6") for s in range(3)]
    J += [train(m, "qrr", s, exp="FU5") for m in ("stack", "a11") for s in FU5_NEW_SEEDS]
    for m in M3:
        J += [train(m, "qrr", s, {"artifacts": FLAW_OV[a]}, f"art_{a}", "FU3") for a in HELD_FLAWS for s in (2, 3, 4)]
        J += [train(m, "qrr", s, {"artifacts": FLAW_OV[NEW_FLAW]}, f"art_{NEW_FLAW}", "FU3") for s in range(5)]
    J += [train("ppo_mv", "qrr", s, exp="FU3") for s in (3, 4)]
    return J


def new_policies():
    """Every policy the follow-up trains (run ids)."""
    return [rid(j["method"], j["family"], j["seed"], j["tag"]) for j in train_jobs()]


def list_a(cfg):
    """No new policy needed. GP100 only."""
    J = [call("fu_e07_traces_a", "brace.exp.special_eval", "e07_eval", out_name="e7_fixed",
              rids=[rid("stack", "regime", s, t) for t in E7_TAGS for s in range(3)])]
    # FU2: post-hoc attacks, policy seeds 0-2 x attacker seeds 0-2 (the seed-0/attacker-0 cells repeat the
    # main study's runs and serve as a reproducibility check)
    for v in ("none", "revised"):
        for m in FU2_POLICIES:
            for s in range(3):
                for a in range(3):
                    r = rid(m, seed=s)
                    J.append(call(f"fu_e13_{v}_{r}_a{a}", "brace.exp.special_eval", "e13_posthoc", rid=r, variant=v,
                                  seed=a, out_dir="followup/e13"))
    # FU4: adversary gate, 3 seeds each (seed 0 repeated as a reproducibility check) + finer budget grid
    for (v, e, f) in E3_CONFIGS + E3_FINE:
        for s in range(3):
            J.append(call(f"fu_e03_{v}_eps{e}_{f}_s{s}", "brace.exp.sim_experiments", "e03_config", variant=v,
                          eps_mult=e, fam=f, seed=s, out_dir="followup/e03"))
    # FU3: fresh-episode (seed 6262) evaluations and prior divergence for existing detection policies
    old = [(r, sim) for r, sim, _ in det_policies() if not det_is_new(r)]
    for sim in sorted({s for _, s in old}):
        J += evals(f"fu6b_{sim}", [r for r, s in old if s == sim], 12, "old")
    J.append(call("fu_prior_ce_old", "brace.exp.followup", "prior_ce", pairs=old, out="prior_ce_old"))
    # long jobs first so they do not finish last
    first = [j for j in J if j["rid"].startswith("fu_e07")]
    return first + [j for j in J if not j["rid"].startswith("fu_e07")]


def list_b(cfg):
    """Evaluations of the new policies. GP100 only, after every training run."""
    from brace.exp.common import kappa_range
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    J = [call("fu_e07_traces_b", "brace.exp.special_eval", "e07_eval", out_name="e7_fixed",
              rids=[rid("stack", "regime", s, "bel_oracle_fx") for s in range(3)])]
    fu5 = [rid(m, f, s) for (m, f) in FU5_GROUPS for s in FU5_NEW_SEEDS]
    fu6 = [rid(m, "qrr", s, "it60") for m in ("brace", "stack") for s in range(3)]
    det_new = [(r, sim) for r, sim, _ in det_policies() if det_is_new(r)]
    det_new_only = [r for r, _ in det_new if r not in fu5]
    J += [call(f"fu_eval_fu_e8_grid_{r}", "brace.exp.evaluation", "eval_job", set_name="fu_e8", rids=[r], kappas=grid,
               tag=f"grid_{r}") for r in fu6]
    held = fu5 + fu6 + det_new_only
    J += evals("fu_e5_knn", held, 2, "n")
    J += evals("fu_e4", fu5 + fu6, 8, "n")
    for f in ("abm", "gen"):
        J += evals(f"fu_e5_{f}", held, 8, "n")
    for sim in sorted({s for _, s in det_new}):
        rr = [r for r, s in det_new if s == sim]
        J += evals(f"fu6b_{sim}", rr, 8, "new")
        if sim != "clean":
            J += evals(f"fu_e6_{sim}", rr, 8, "new")
    flaw_new = [r for r, s in det_new if s != "clean"]
    J += evals("fu_e6_clean", flaw_new, 8, "new")
    J.append(call("fu_prior_ce_new", "brace.exp.followup", "prior_ce", pairs=det_new, out="prior_ce_new"))
    return J


# ----------------------------------------------------------------------------- prior divergence (FU3)
def prior_ce(cfg, pairs: list, out: str, B: int = 1024):
    """Mean -log pi0(a) of each policy on its own training simulator, fresh episodes (fu6b_*, seed 6262)."""
    import pandas as pd
    from brace.exp.common import episode_draws, evaluate, load_policy
    from brace.exp.evaluation import eval_sets, make_eval_env
    from brace.exp.methods import policy_path
    from brace.exp.special_eval import PriorCE
    rows = []
    for sim in sorted({s for _, s in pairs}):
        spec = eval_sets(cfg)[f"fu6b_{sim}"]
        env = make_eval_env(cfg, spec, B)
        draws = episode_draws(cfg, B, spec["seed"])
        for r, s in pairs:
            if s != sim:
                continue
            if not policy_path(r).exists():
                raise RuntimeError(f"missing policy {r}")
            w = PriorCE(load_policy(policy_path(r), greedy=True))
            evaluate(w, env, draws)
            rows.append({"run_id": r, "sim": sim, "prior_ce": float((w.ce / max(w.n, 1)).mean())})
    FU.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FU / f"{out}.csv", index=False)


# ----------------------------------------------------------------------------- CLI
def write_lists(cfg):
    from brace.utils.common import ROOT
    for name, J in (("train", train_jobs()), ("a", list_a(cfg)), ("b", list_b(cfg))):
        p = Path(ROOT) / "logs" / f"jobs_fu_{name}.jsonl"
        with open(p, "w") as f:
            for j in J:
                f.write(json.dumps(j) + "\n")
        print(f"{p}: {len(J)} jobs")


if __name__ == "__main__":
    from brace.utils.common import load_config
    cfg = load_config()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "lists"
    if cmd == "lists":
        write_lists(cfg)
    elif cmd == "analyse":
        from brace.exp.followup_analysis import main as analyse
        analyse()
