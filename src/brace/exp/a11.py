"""Amendment A11 (configs/v2_prereg.yaml): per-dataset replication. Every function runs inside one dataset's study
root (BRACE_ROOT = /wd/users/s24124/BRACE_A11/<name> on the cluster, ~/brace_dgx/a11/roots/<name> on the DGX), with the
main study's code and settings unchanged.

  python -m brace.exp.a11 lists_pre            -> logs/jobs_a11_{d,c1,c2,tA,tB,tC}.jsonl  (data, calibration, training)
  python -m brace.exp.a11 lists_eval           -> logs/jobs_a11_{ev,evx,fd}.jsonl (DGX: simulator sets) and
                                                  logs/jobs_a11_{evr,evxr,fr}.jsonl (cluster CPU: replay sets);
                                                  needs results/prior/kappa_range.json (e8 grid of the dataset)
  python -m brace.exp.a11 link_nas DIR         -> checkpoints/policies/<m>@<f>_nas_s<k>.pt -> DIR/<m>@<f>_s<k>.pt
                                                  (the main study's policies, trained on Nasdaq; run-id tag "nas")
Lists (order inside each = priority): d data (CPU), c1 the two cached-fit jobs of the training calibration, c2
assembly (training / validation / test / later-test / high-volatility simulators, behaviour prior and kappa range,
day tables, then the evaluation lists); tA = t1 + t3a + the A10 control stack@qrr (no dependencies), tB = t2 + t3b
(corrections on tA policies), tC = t3c (seed ensembles of tB policies).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from brace.exp import v2 as V
from brace.utils.common import CKPT, CODE_ROOT, DATA_PROC, LOGS, RESULTS, load_config

S5 = list(range(5))
CONTROL = [V.rid("stack", "qrr", "", s) for s in S5]                     # A10 control: PPO on qrr, no adversary
STEPS_A = ["residual", "boot0", "mdqr", "knn_abm_occ"]                   # split of the main study's two step jobs
STEPS_B = ["residual_unbounded", "residual_notrade", "generative", "hawkes", "boot1"]
SIM_PRIORITY = (["v2_test", "v2_heldout_test", "v2_oot", "v2_heldout_oot"] + V.PERTURB + V.SHIFTS + ["v2_val"]
                + V.UNSEEN)
CROSS_SETS = V.PRIMARY + V.SHIFTS + V.PERTURB                            # trained-on-Nasdaq comparison (A11)
REPLAY = ["rp_test", "rp_oot", "rp_heldout_test", "rp_heldout_oot"]
FILL_POL = (["brace@qrr_s%d" % s for s in S5] + CONTROL + [V.rid("stack", "qr", "", s) for s in S5]
            + ["ac_cal@qrr_s0", "ac_lo@qrr_s0", "twap_l1@qrr_s0"])
EVO_FIRST = ("es", "ppo_es", "ac_cem", "cma", "cem", "ga", "ars", "snes")


def all_rids():
    """The 64 methods of A11: the 63 of A6 plus the A10 control, in the main study's run ids."""
    return V.all_rids() + V.ext_rids() + CONTROL


def nas_rid(r):
    m, rest = r.split("@", 1)
    fam, seed = rest.rsplit("_s", 1)
    return f"{m}@{fam}_nas_s{seed}"


def _call(job_id, module, fn, **kw):
    return {"kind": "call", "module": module, "fn": fn, "kwargs": kw, "rid": job_id}


# ------------------------------------------------------------------ jobs
def data_job(cfg, ticker: str):
    """The main study's data step (scripts/v2_data_one.py) for one stock. On the DGX the book files sit in another
    folder (env A11_BOOKS); only the reading path changes, the config file stays the same everywhere."""
    from dataclasses import asdict
    from brace.data.itch import process_asset
    from brace.utils.common import save_json
    books = os.environ.get("A11_BOOKS")
    if books:
        cfg = copy.deepcopy(cfg)
        cfg["data"]["itch_dir"] = books
    p, mp = DATA_PROC / f"events_{ticker}.parquet", DATA_PROC / f"meta_{ticker}.json"
    if p.exists() and mp.exists():
        return
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    r = process_asset(ticker, cfg)
    cols = [c for c in r["events"].columns if c != "grp"]
    tmp = p.with_suffix(".tmp.parquet")
    r["events"][cols].to_parquet(tmp, index=False)
    tmp.replace(p)
    save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
    print(f"A11_DATA_DONE {ticker} {r['stats']['n_events_qr']} QR events", flush=True)


def calib_steps(cfg, steps: list):
    """Cached fits of the training calibration (brace.calib.pipeline.run_step), as the main study's step jobs."""
    from brace.calib import fit as F_
    from brace.calib.pipeline import run_step
    from brace.utils.common import set_seed
    set_seed(0)
    tab, ex = F_.build_tables(cfg, "train")
    F_.fit_theta(tab, ex, cfg, dev="cuda", cache_name="train")
    for st in steps:
        run_step(st, cfg, tab, ex, "cuda")
        print(f"A11_CALIB_STEP_DONE {st}", flush=True)


def calib_assemble(cfg):
    """The main study's assembly job (scripts/v2_calib_assemble.sbatch): training simulators, the evaluation
    simulators of every period, behaviour prior and kappa range, day tables; then this dataset's evaluation lists."""
    from brace.calib.pipeline import run
    from brace.exp.sim_experiments import fit_prior_job
    if not (DATA_PROC / "sim_params_train.pt").exists():
        run(cfg, parts=("train",))
    assert (DATA_PROC / "sim_params_train.pt").exists(), "training simulator not assembled"
    need = [DATA_PROC / f"sim_params_{s}.pt" for s in ("val", "test", "hivol", "oot")]
    if not all(p.exists() for p in need):
        run(cfg, parts=("val", "test", "hivol", "eval:oot"))
    if not (RESULTS / "prior" / "kappa_range.json").exists():
        print(fit_prior_job(cfg), flush=True)
    r = subprocess.run([sys.executable, "-I", "-u", str(CODE_ROOT / "scripts" / "v2_day_tables.py")],
                       env=dict(os.environ), capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if r.returncode != 0 or "V2_DAY_TABLES_DONE" not in r.stdout:
        raise RuntimeError("day tables failed")
    write_lists(lists_eval(cfg))
    print("A11_CALIB_DONE", flush=True)


# ------------------------------------------------------------------ lists
def _evo_first(jobs):
    return sorted(jobs, key=lambda j: j.get("method") not in EVO_FIRST)


def lists_pre(cfg):
    tickers = list(cfg["data"]["assets"])
    d = [_call(f"a11_data_{tk}", "brace.exp.a11", "data_job", ticker=tk) for tk in tickers]
    c1 = [_call("a11_calib_steps_A", "brace.exp.a11", "calib_steps", steps=STEPS_A),
          _call("a11_calib_steps_B", "brace.exp.a11", "calib_steps", steps=STEPS_B)]
    c2 = [_call("a11_calib_assemble", "brace.exp.a11", "calib_assemble")]
    core, ext = V.lists(cfg), V.lists_ext(cfg)
    t10 = [V.train("stack", "qrr", s) for s in S5]
    tA = _evo_first(core["t1"] + ext["t3a"] + t10)
    tB = _evo_first(core["t2"] + ext["t3b"])
    return {"d": d, "c1": c1, "c2": c2, "tA": tA, "tB": tB, "tC": ext["t3c"]}


def _chunks(dst, name, rids, n, prefix="x"):
    for i in range(0, len(rids), n):
        dst.append(_call(f"eval_{name}_{prefix}{i // n}", "brace.exp.evaluation", "eval_job", set_name=name,
                         rids=rids[i:i + n], tag=f"{prefix}{i // n}"))


def lists_eval(cfg):
    from brace.exp.common import kappa_range
    kp = RESULTS / "prior" / "kappa_range.json"
    assert kp.exists(), "kappa range of this dataset missing: run the calibration first"
    allp = all_rids()
    nas = [nas_rid(r) for r in allp]
    ev, evx, evr, evxr = [], [], [], []
    for name in SIM_PRIORITY:
        _chunks(ev, name, allp, 2 if name == "e5_knn" else 8)
    kr = kappa_range()
    grid = [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]
    sched = set(V.SCHEDULES) | {m for m, f, t, S, _ in V.T3A if S == [0]} | {m for m, *_ in V.T3C}
    grid_rids = [r for r in allp if r.split("@")[0] not in sched and int(r.rsplit("_s", 1)[1]) < 5]
    grid_rids += [V.rid("ac_budget", "qrr", "", 0)]
    for r in grid_rids:
        ev.append(_call(f"eval_e8_grid_{r}", "brace.exp.evaluation", "eval_job", set_name="e8", rids=[r],
                        kappas=grid, tag=f"grid_{r}"))
    for name in V.day_sets(cfg):
        _chunks(ev, name, allp, 8)
    for name in CROSS_SETS:
        _chunks(evx, name, nas, 2 if name == "e5_knn" else 8, prefix="nas")
    for name in REPLAY:
        _chunks(evr, name, allp, 16)
        _chunks(evxr, name, nas, 16, prefix="nas")
    fd = [_call("a11fills_v2_test_p0", "brace.exp.a10", "fills_job", set_name="v2_test", rids=FILL_POL, tag="p0")]
    fr = [_call("a11fills_rp_test_p0", "brace.exp.a10", "fills_job", set_name="rp_test", rids=FILL_POL, tag="p0")]
    return {"ev": ev, "evx": evx, "fd": fd, "evr": evr, "evxr": evxr, "fr": fr}


def write_lists(L, prefix="jobs_a11"):
    LOGS.mkdir(parents=True, exist_ok=True)
    for k, v in L.items():
        with open(LOGS / f"{prefix}_{k}.jsonl", "w") as f:
            for j in v:
                f.write(json.dumps(j) + "\n")
        print(k, len(v), flush=True)


def link_nas(src: str):
    """Symlink the main study's 266 policies into this root under the run-id tag nas."""
    src = Path(src)
    dst = CKPT / "policies"
    dst.mkdir(parents=True, exist_ok=True)
    n = miss = 0
    for r in all_rids():
        p = src / f"{r}.pt"
        if not p.exists():
            miss += 1
            print("missing main policy", r)
            continue
        q = dst / f"{nas_rid(r)}.pt"
        if not q.exists():
            q.symlink_to(p)
            n += 1
    print(f"linked {n} main-study policies (tag nas); missing {miss}")


if __name__ == "__main__":
    cfg = load_config()
    assert cfg["v2"].get("a11_dataset"), "not an A11 study root (set BRACE_ROOT)"
    cmd = sys.argv[1]
    if cmd == "lists_pre":
        write_lists(lists_pre(cfg))
    elif cmd == "lists_eval":
        write_lists(lists_eval(cfg))
    elif cmd == "link_nas":
        link_nas(sys.argv[2])
    else:
        sys.exit(f"unknown command {cmd}")
