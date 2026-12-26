"""Evaluation sets (frozen policies, common random numbers) and the sharded evaluation worker.
Episode-level records are written to results/episodes/<set>/<run_id>.parquet (source of truth)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brace.exp.common import episode_draws, evaluate, kappa_range, load_policy
from brace.exp.methods import policy_path
from brace.exp.plan import ARTIFACTS, TEST_FAMILIES
from brace.sim.factory import load_params, make_env
from brace.utils.common import RESULTS, get_logger, load_json, run_record

log = get_logger("evaluation")
EP_DIR = RESULTS / "episodes"


def eval_sets(cfg) -> dict:
    """name -> spec(params, family, assets, draws kwargs, env kwargs)."""
    tr = cfg["data"]["train_assets"]
    ex = cfg["execution"]
    S = {"e4": dict(params="test", family="qrr", assets=tr, seed=4242),
         "e8": dict(params="test", family="qrr", assets=tr, seed=4848)}
    for f in TEST_FAMILIES:
        S[f"e5_{f}"] = dict(params="train", family=f, assets=tr, seed=5151)
    for a in list(ARTIFACTS) + ["clean"]:
        S[f"e6_{a}"] = dict(params="train", family="qrr", assets=tr, seed=6161, occupancy=True,
                            artifacts=ARTIFACTS.get(a))
    S["e7"] = dict(params="train", family="regime", assets=tr, seed=7171)
    S["e9_assets"] = dict(params="train", family="qrr", assets=cfg["data"]["heldout_assets"], seed=9191)
    S["e9_horizon"] = dict(params="test", family="qrr", assets=tr, seed=9192, horizons=[60.0 * ex["test_horizon_min"]])
    S["e9_size"] = dict(params="test", family="qrr", assets=tr, seed=9193, q_range=[ex["q_over_v_test"]] * 2)
    S["e9_hivol"] = dict(params="hivol", family="qrr", assets=tr, seed=9194)
    S["e9_crypto"] = dict(params="crypto", family="qr", assets=["SOLUSD"], seed=9195)
    S["e12_val"] = dict(params="val", family="qrr", assets=tr, seed=1212)
    for m in ("never", "always"):
        S[f"e12_cancel_{m}"] = dict(params="val", family="qrr", assets=tr, seed=1212, artifacts={"cancel_mode": m})
    for nm, pert in (("noise0.05", {"obs_noise": 0.05}), ("noise0.2", {"obs_noise": 0.2}),
                     ("lat10", {"latency_events": 10}), ("lat50", {"latency_events": 50}),
                     ("missing", {"missing_levels": True})):
        S[f"e13_{nm}"] = dict(params="test", family="qrr", assets=tr, seed=1313, perturb=pert)
    for sc in (0.8, 1.2):
        S[f"e13_scale{sc}"] = dict(params="test", family="qrr", assets=tr, seed=1313, scale=sc)
    S["e13_base"] = dict(params="test", family="qrr", assets=tr, seed=1313)
    # follow-up study (configs/followup_prereg.yaml). fu_* = the same specs in separate folders, so the main
    # study's episode files are never touched; fu6b_* = flaw simulators with fresh episodes (seed 6262) for
    # the detection signals; queue_front = the new held-out flaw type.
    fu_art = dict(ARTIFACTS, queue_front={"queue_front": True})
    for a in list(fu_art) + ["clean"]:
        S[f"fu_e6_{a}"] = dict(params="train", family="qrr", assets=tr, seed=6161, occupancy=True, artifacts=fu_art.get(a))
        S[f"fu6b_{a}"] = dict(params="train", family="qrr", assets=tr, seed=6262, occupancy=True, artifacts=fu_art.get(a))
    for n in ("e4", "e8", "e5_knn", "e5_abm", "e5_gen"):
        S[f"fu_{n}"] = dict(S[n])
    # Nasdaq 2025 study (BRACE_N25): out-of-time days (params "oot") and held-out stocks on the test and out-of-time days
    ho = cfg["data"]["heldout_assets"]
    S["n25_oot"] = dict(params="oot", family="qrr", assets=tr, seed=2525)
    S["n25_heldout_test"] = dict(params="test", family="qrr", assets=ho, seed=2526)
    S["n25_heldout_oot"] = dict(params="oot", family="qrr", assets=ho, seed=2527)
    # stage D (configs/n25_search.yaml): fresh confirmation stocks, test day, simulator built in BRACE_N25F
    S["n25_fresh_test"] = dict(params="fresh", family="qrr", assets=["NVDA", "TSLA", "AMD", "AVGO", "NFLX"], seed=2529)
    # stage D descriptive stress / risk-budget sets: the same specs in separate folders (d_*), all evaluated on the B200
    for n in ("e8", "e5_knn", "e5_abm", "e5_gen", "e9_hivol", "e9_horizon", "e9_size", "e13_base", "e13_noise0.2",
              "e13_lat50", "e13_missing", "e13_scale0.8", "e13_scale1.2"):
        S[f"d_{n}"] = dict(S[n])
    return S


def make_eval_env(cfg, spec, B):
    P = load_params(spec["params"])
    kw = {}
    for k in ("artifacts", "perturb", "scale"):
        if spec.get(k) is not None:
            kw[k] = spec[k]
    if spec.get("occupancy"):
        kw["occupancy"] = True
    return make_env(spec["family"], P, cfg, spec["assets"], B, seed=spec["seed"], **kw)


def eval_job(cfg, set_name: str, rids: list, kappas: list | None = None, B: int | None = None, tag: str = ""):
    """Evaluate run ids on one evaluation set (one env, CRN draws). Skips existing outputs."""
    spec = eval_sets(cfg)[set_name]
    # 2048 episodes for the headline sets (E4 main table, E8 constraint grid); 1024 elsewhere (compute,
    # shared GPUs). Common random numbers are kept within every set.
    full = set_name.removeprefix("fu_").removeprefix("d_") in ("e4", "e8") or set_name.startswith("n25_")
    B = B or (cfg["eval"]["n_episodes"] if full else cfg["eval"]["n_episodes"] // 2)
    out_dir = EP_DIR / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rids if not (out_dir / f"{r}.parquet").exists()]
    rec = f"eval_{set_name}{('_' + tag) if tag else ''}"
    if not todo:
        run_record("calls", rec, cfg, "done", {"n": 0})
        return
    env = make_eval_env(cfg, spec, B)
    kr = kappa_range()
    ks = kappas or [kr["k_ref"]]
    missing = []
    for rid in todo:
        if (out_dir / f"{rid}.parquet").exists():      # finished meanwhile by another chunk / host
            continue
        p = policy_path(rid) if not rid.startswith("prior") else None
        if rid == "prior":
            from brace.exp.sim_experiments import _prior_as_policy
            pol = _prior_as_policy()
        elif not p.exists():
            log.warning(f"missing policy {rid}")
            missing.append(rid)
            continue
        else:
            pol = load_policy(p, greedy=True)
        dfs = []
        for k in ks:
            draws = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"),
                                  kappa=k)
            df = evaluate(pol, env, draws)
            df["kappa"] = k
            dfs.append(df)
        df = pd.concat(dfs, ignore_index=True)
        df["run_id"] = rid
        df["eval_set"] = set_name
        tmp = out_dir / f".{rid}.{os.getpid()}.tmp"            # atomic: another host may write the same file
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out_dir / f"{rid}.parquet")
        log.info(f"{set_name} {rid}: mean_hs={df.is_hs.mean():.3f} mean_bps={df.is_bps.mean():.3f}")
    if missing:
        # not 'done': a later run of this chunk evaluates only these (existing outputs are skipped)
        raise RuntimeError(f"{set_name}: {len(missing)} policies not trained yet: {missing}")
    run_record("calls", rec, cfg, "done", {"n": len(todo)})


def load_set(set_name: str, rids: list | None = None) -> pd.DataFrame:
    d = EP_DIR / set_name
    files = sorted(d.glob("*.parquet")) if rids is None else [d / f"{r}.parquet" for r in rids]
    dfs = [pd.read_parquet(f) for f in files if f.exists()]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
