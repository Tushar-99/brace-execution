"""Master pipeline. Phases (run in order; each is resumable / skips completed work):

  data       LOBSTER + Tardis preprocessing
  calibrate  all simulator families (train), test/val/high-vol evaluation sims, crypto sim
  prior      behaviour prior (AWR) and kappa range
  sim        E0 (QR calibration, recovery), E1 fidelity, E2 impact, E3 adversary calibration
  train      every training run of the plan (E0, E4-E13)
  eval       frozen-policy evaluations (episode-level parquet records)
  special    E6 prior divergence, E7 traces, E12 Sobol, E13 post-hoc adversaries, E14, E15, F23-F25 data
  report     analyses, figures, tables, claims-evidence report

Usage: python scripts/run_all.py [phase ...] [--gpus 0,1] [--per-gpu 2]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PY = str(ROOT / ".venv" / "bin" / "python")


def sh(args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=str(ROOT), check=True)


def run_jobs(jobs, name, gpus, per_gpu):
    p = ROOT / "logs" / f"jobs_{name}.jsonl"
    p.parent.mkdir(exist_ok=True)
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    sh([PY, "scripts/run_jobs.py", str(p), "--gpus", gpus, "--per-gpu", str(per_gpu)])


def call(module, fn, job_id, /, **kw):
    # job_id is positional-only so that job kwargs may themselves be called `rid` (e.g. e13_posthoc)
    return {"kind": "call", "module": module, "fn": fn, "kwargs": kw, "rid": job_id}


def chunks(x, n):
    return [x[i:i + n] for i in range(0, len(x), n)]


def eval_plan(cfg):
    from brace.exp.plan import ARTIFACTS, E5_ROWS, HELDOUT_FAMILIES, SCHEDULE_METHODS, TEST_FAMILIES, training_jobs
    from brace.exp.common import kappa_range
    kr = kappa_range()
    J = training_jobs(cfg, kr)
    rid = lambda j: f"{j['method']}@{j['family']}{('_' + j['tag']) if j['tag'] else ''}_s{j['seed']}"
    by = {}
    for j in J:
        for e in j["exps"]:
            by.setdefault(e, []).append(rid(j))
    S = cfg["eval"]["seeds_main"]
    e4 = sorted(set(by["E4"] + by.get("E10", []) + by.get("E11", []) + [r for r in by["E5"] if "@qrr" in r] +
                    [r for r in by["E5"] if r.startswith("stack@")] + ["prior"]))
    e5_core = sorted(set(by["E5"] + by["E5-oracle"] + by["E4"]))
    e5_held = sorted(set(e5_core + by.get("E6", []) + by.get("E11", []) + by.get("E10", [])))
    sets = {"e4": e4}
    for f in TEST_FAMILIES:
        sets[f"e5_{f}"] = e5_held if f in HELDOUT_FAMILIES else e5_core
    e6 = sorted(set(by["E6"] + [f"stack@qrr_s{s}" for s in cfg["eval"]["seeds_ablation"]] +
                    [f"ppo_mv@qrr_s{s}" for s in cfg["eval"]["seeds_ablation"]] + ["a11@qrr_s0"]))
    for a in list(ARTIFACTS) + ["clean"]:
        sets[f"e6_{a}"] = e6
    finals = [f"brace@qrr_s{s}" for s in S] + [f"stack@qrr_s{s}" for s in S] + [f"a4@qrr_s{s}" for s in S] + \
             ["a11@qrr_s0", "ac_cal@qrr_s0", "twap@qrr_s0"]
    acfront = [f"acfront@qrr_kT{k}_s0" for k in (0.01, 0.5, 1, 2, 3, 4, 6, 8)]
    for ax in ("assets", "horizon", "size", "hivol", "crypto"):
        sets[f"e9_{ax}"] = finals + acfront
    sets["e12_val"] = sorted(set(by["E12"] + ["brace@qrr_s0"]))
    sets["e12_cancel_never"] = ["brace@qrr_s0"]
    sets["e12_cancel_always"] = ["brace@qrr_s0"]
    for p in ("noise0.05", "noise0.2", "lat10", "lat50", "missing", "scale0.8", "scale1.2", "base"):
        sets[f"e13_{p}"] = finals
    return sets, by, kr, acfront


def expected_eval_items(cfg):
    """Every (eval set, run id, kappas) the evaluation phase must produce (one parquet each)."""
    from brace.exp.methods import policy_path
    from brace.exp.plan import KAPPA_FIXED_FRACS
    sets, by, kr, acfront = eval_plan(cfg)
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    SA = cfg["eval"]["seeds_ablation"]
    items = [(n, r, None) for n, rids in sets.items() for r in rids]
    items += [("e8", f"{m}@qrr_s{s}", grid) for m in ("brace", "stack") for s in cfg["eval"]["seeds_main"]]
    items += [("e8", f"stack@qrr_alpha090_s{s}", grid) for s in SA]
    items += [("e8", r, None) for r in acfront + [f"ppo_mv@qrr{t}_s{s}" for t in ("", "_eta0.5", "_eta8.0") for s in SA]]
    for fr in KAPPA_FIXED_FRACS:
        k = round(kr["k_lo"] + fr * (kr["k_hi"] - kr["k_lo"]), 4)
        items += [("e8", f"stack@qrr_kappa{fr}_s{s}", [k]) for s in SA]
    # only policies that exist can be evaluated
    return [it for it in items if it[1] == "prior" or policy_path(it[1]).exists()]


def ensure_eval_complete(cfg, G, PG, max_idle=3600, poll=60):
    """Barrier before the special phase: evaluation chunks may be spread over several hosts and job lists
    (early passes, re-chunked sets), so wait until every expected parquet exists and is readable; then
    evaluate any gap directly. Gives up waiting after `max_idle` s without a new parquet."""
    import time
    import pyarrow.parquet as pq
    from brace.exp.evaluation import EP_DIR
    items = expected_eval_items(cfg)
    path = lambda it: EP_DIR / it[0] / f"{it[1]}.parquet"
    last_n, last_t = -1, time.time()
    while True:
        n = sum(path(it).exists() for it in items)
        print(f"eval completeness: {n}/{len(items)} parquets", flush=True)
        if n == len(items):
            break
        if n != last_n:
            last_n, last_t = n, time.time()
        elif time.time() - last_t > max_idle:
            print(f"no progress for {max_idle}s; evaluating the {len(items) - n} missing items here", flush=True)
            break
        time.sleep(poll)
    bad = []
    for it in items:
        p = path(it)
        if p.exists():
            try:
                pq.read_metadata(p)
            except Exception:                       # corrupted by a concurrent write: redo it
                p.unlink(missing_ok=True)
                bad.append(it[1])
    if bad:
        print(f"removed {len(bad)} unreadable parquets: {bad}", flush=True)
    miss = [it for it in items if not path(it).exists()]
    if miss:
        J = [call("brace.exp.evaluation", "eval_job", f"eval_{n}_fix_{r}", set_name=n, rids=[r], kappas=k,
                  tag=f"fix_{r}") for n, r, k in miss]
        print(f"evaluating {len(J)} missing items", flush=True)
        run_jobs(J, "eval_fix", G, PG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="*", default=["data", "calibrate", "prior", "sim", "train", "eval", "special", "report"])
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per-gpu", type=int, default=2)
    # early evaluation while the last training runs finish: no training barrier, separate job-list names
    # (same chunk ids, so nothing is evaluated twice; chunks with untrained policies fail and are redone later)
    ap.add_argument("--no-barrier", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for logs/jobs_<phase><tag>.jsonl")
    a = ap.parse_args()
    from brace.utils.common import load_config, DATA_PROC, CKPT
    cfg = load_config()
    G, PG = a.gpus, a.per_gpu
    if "data" in a.phases:
        sh([PY, "scripts/prepare_data.py"])
        if not (DATA_PROC / "events_SOLUSD.parquet").exists():
            sh([PY, "scripts/prepare_crypto.py"])
    if "calibrate" in a.phases:
        parts = [p for p in ("train", "test", "val", "hivol") if not (DATA_PROC / f"sim_params_{p}.pt").exists()]
        if parts:
            sh([PY, "scripts/calibrate.py", *parts])
        if not (DATA_PROC / "sim_params_crypto.pt").exists():
            sh([PY, "-c", "import sys; sys.path.insert(0,'src'); from brace.utils.common import load_config; "
                          "from brace.data.tardis import build_crypto_params; build_crypto_params(load_config())"])
    if "prior" in a.phases:
        run_jobs([call("brace.exp.sim_experiments", "fit_prior_job", "prior")], "prior", G.split(",")[0], 1)
    if "sim" in a.phases or "simtrain" in a.phases:
        J = [call("brace.exp.sim_experiments", "e00", "e00"), call("brace.exp.sim_experiments", "e01", "e01"),
             call("brace.exp.sim_experiments", "e02", "e02")]
        for v in ("likelihood", "knowledge", "revised"):
            for e in (0.5, 1.0, 2.0, 4.0):
                J.append(call("brace.exp.sim_experiments", "e03_config", f"e03_{v}_eps{e}_qrr_s0", variant=v, eps_mult=e))
        J.append(call("brace.exp.sim_experiments", "e03_config", "e03_revised_eps1.0_qrr_unbounded_s0",
                      variant="revised", eps_mult=1.0, fam="qrr_unbounded"))
        J.append(call("brace.exp.sim_experiments", "e03_config", "e03_none_eps1.0_qrr_s0", variant="none", eps_mult=1.0))
        if "simtrain" in a.phases:
            sim_jobs = J
        else:
            run_jobs(J, "sim", G, PG)
    if "train" in a.phases or "simtrain" in a.phases:
        from brace.exp.plan import training_jobs
        from brace.exp.common import kappa_range
        J = training_jobs(cfg, kappa_range())
        # longest jobs first (adversarial / ensembles), then the rest
        heavy = ("brace", "brace_lik", "brace_know", "brace_mean", "rambo", "a3", "a4", "mopo")
        J.sort(key=lambda j: (j["method"] not in heavy, j["method"] in ("twap", "vwap", "pov", "twap_l1", "cj", "imb")))
        if "simtrain" in a.phases:            # simulator experiments interleaved with training
            J = J[:20] + sim_jobs + J[20:]
        run_jobs(J, "train", G, PG)
    if "eval" in a.phases:
        # training jobs may still be running on another host (SLURM worker): wait for them first
        from run_jobs import wait_for_claimed
        rp = ROOT / "logs" / "jobs_resume.jsonl"
        if rp.exists() and not a.no_barrier:
            wait_for_claimed([json.loads(l) for l in open(rp) if l.strip()], label="(training)")
        from brace.exp.common import save_policy
        from brace.exp.methods import policy_path
        sets, by, kr, acfront = eval_plan(cfg)
        for r in acfront:
            k = float(r.split("_kT")[1].split("_s")[0])
            if not policy_path(r).exists():
                save_policy(policy_path(r), "schedule", {"kind": "ac", "placement": 0, "kappaT": k}, meta={"E8": "AC frontier"})
        J = []
        for name, rids in sets.items():
            if name == "e5_knn":   # cap-bound (~5 GPU-min per policy): small chunks so every free GPU can help
                for i, ch in enumerate(chunks(rids, 2)):
                    J.append(call("brace.exp.evaluation", "eval_job", f"eval_{name}_c{i}", set_name=name, rids=ch,
                                  tag=f"c{i}"))
                continue
            for i, ch in enumerate(chunks(rids, 12)):
                J.append(call("brace.exp.evaluation", "eval_job", f"eval_{name}_{i}", set_name=name, rids=ch, tag=str(i)))
        # E8: kappa grid for kappa-conditioned policies; per-kappa policies at their own kappa
        grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
        grid_rids = [f"{m}@qrr_s{s}" for m in ("brace", "stack") for s in cfg["eval"]["seeds_main"]] + \
                    [f"stack@qrr_alpha090_s{s}" for s in cfg["eval"]["seeds_ablation"]]
        for r in grid_rids:   # one chunk per policy: 10 kappas x 2048 episodes each, so the grid does not straggle
            J.append(call("brace.exp.evaluation", "eval_job", f"eval_e8_grid_{r}", set_name="e8", rids=[r],
                          kappas=grid, tag=f"grid_{r}"))
        J.append(call("brace.exp.evaluation", "eval_job", "eval_e8_misc", set_name="e8",
                      rids=acfront + [f"ppo_mv@qrr{t}_s{s}" for t in ("", "_eta0.5", "_eta8.0") for s in cfg["eval"]["seeds_ablation"]],
                      tag="misc"))
        # slowest chunks first (cap-bound KNN market, kappa grid, Hawkes) so they do not finish last
        cost = lambda j: next((k for k, p in enumerate(("eval_e5_knn_", "eval_e8_grid", "eval_e5_hawkes_", "eval_e4_",
                                                          "eval_e5_sdhawkes_")) if j["rid"].startswith(p)), 9)
        J.sort(key=cost)
        run_jobs(J, "eval" + a.tag, G, PG)
        # per-kappa policies (own budget each; separate parquet names avoid clashes)
        from brace.exp.plan import KAPPA_FIXED_FRACS
        J = []
        for fr in KAPPA_FIXED_FRACS:
            k = round(kr["k_lo"] + fr * (kr["k_hi"] - kr["k_lo"]), 4)
            J.append(call("brace.exp.evaluation", "eval_job", f"eval_e8_k{fr}", set_name="e8",
                          rids=[f"stack@qrr_kappa{fr}_s{s}" for s in cfg["eval"]["seeds_ablation"]], kappas=[k], tag=f"k{fr}"))
        run_jobs(J, "eval_e8k" + a.tag, G, PG)
    if "special" in a.phases:
        if not a.no_barrier:
            ensure_eval_complete(cfg, G, PG)       # all evaluation outputs, from every host and job list
        sets, by, kr, acfront = eval_plan(cfg)
        J = [call("brace.exp.special_eval", "e06_prior_ce", "e06_prior_ce", rids=sets["e6_clean"]),
             call("brace.exp.special_eval", "e07_eval", "e07_eval", rids=by["E7"]),
             call("brace.exp.special_eval", "e14", "e14"),
             call("brace.exp.extras", "e12_sobol", "e12_sobol"),
             call("brace.exp.extras", "policy_map", "policy_map"),
             call("brace.exp.extras", "adversary_map", "adversary_map"),
             call("brace.exp.extras", "example_paths", "example_paths"),
             call("brace.eval.replay", "e15", "e15", rids=["brace@qrr_s0", "stack@qrr_s0", "twap@qrr_s0", "ac_cal@qrr_s0", "a11@qrr_s0"]),
             call("brace.exp.sim_experiments", "e00_ddqn_eval", "e00_ddqn")]
        for rid in ("brace@qrr_s0", "stack@qrr_s0", "a4@qrr_s0", "a11@qrr_s0", "ppo_dr@qrr_s0"):
            for v in ("revised", "none"):
                J.append(call("brace.exp.special_eval", "e13_posthoc", f"e13_posthoc_{v}_{rid}", rid=rid, variant=v))
        run_jobs(J, "special", G, PG)
    if "report" in a.phases:
        sh([PY, "scripts/make_report.py"])


if __name__ == "__main__":
    main()
