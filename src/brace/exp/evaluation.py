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
    # BRACE v2 (docs/DESIGN.md 3): primary sets on the nominal QR-R simulators of each period; per-day sets on the
    # queue-reactive tables of single test / later-test days (tasks of the day-level analysis)
    if cfg.get("v2"):
        S["v2_val"] = dict(params="val", family="qrr", assets=tr, seed=2600)
        S["v2_test"] = dict(params="test", family="qrr", assets=tr, seed=2601)
        S["v2_oot"] = dict(params="oot", family="qrr", assets=tr, seed=2602)
        S["v2_heldout_test"] = dict(params="test", family="qrr", assets=ho, seed=2603)
        S["v2_heldout_oot"] = dict(params="oot", family="qrr", assets=ho, seed=2604)
        days = [d["date"] for d in cfg["data"]["days"] if d["split"] in ("test", "oot")]
        for i, d in enumerate(days):
            S[f"v2_dayT_{d}"] = dict(params=f"day_{d}", family="qr", assets=tr, seed=2610 + i)
            S[f"v2_dayH_{d}"] = dict(params=f"day_{d}", family="qr", assets=ho, seed=2630 + i)
        mk = cfg.get("v2_markets", {})
        for m, sp, sd in (("untouched", "test", 2650), ("untouched", "oot", 2651), ("iex", "test", 2652),
                          ("iex", "oot", 2653), ("chix", "test", 2654), ("crypto", "test", 2655)):
            if mk.get(m):
                S[f"v2_{m}_{sp}"] = dict(params=f"{m}_{sp}", family="qr", assets=mk[m], seed=sd)
        # standard benchmarks (amendment A6, configs/v2_prereg.yaml). "shares" fixes the order size in shares (per
        # stock: q = shares / daily volume of that stock in the simulator's period) instead of a fraction of volume.
        # Task grid of Nevmyvaka, Feng & Kearns (ICML 2006): AMZN, NVDA, QCOM x 5,000 / 10,000 shares x 2 / 8 min.
        # (They used 4 or 8 decision points; the policies here act at the study's N = 10.)
        for i, (sh, h) in enumerate(((5000, 2), (5000, 8), (10000, 2), (10000, 8))):
            S[f"v2_nfk_{sh // 1000}k_{h}m"] = dict(params="test", family="qrr", assets=["AMZN", "NVDA", "QCOM"],
                                                     seed=2700 + i, horizons=[60.0 * h], shares=sh)
            # the free LOBSTER sample day (2012-06-21, five stocks): same grid on its queue-reactive simulator
            S[f"v2_lob12_{sh // 1000}k_{h}m"] = dict(params="lob12_test", family="qr", assets=LOB12, seed=2710 + i,
                                                       horizons=[60.0 * h], shares=sh)
        S["v2_lob12"] = dict(params="lob12_test", family="qr", assets=LOB12, seed=2720)   # the study's own task mix
        # amendment A9 (configs/v2_prereg.yaml, exploratory, written after the core results): (a) forty more held-out
        # Nasdaq stocks on simulators of their own periods (family qr, as the untouched stocks); (b) replay of the
        # recorded order flow (brace.replay.replay) - spec keys replay / market (events folder) / split
        ho40 = mk.get("ho40") or []
        if ho40:
            for sp, sd in (("test", 2660), ("oot", 2661)):
                S[f"v2_ho40_{sp}"] = dict(params=f"ho40_{sp}", family="qr", assets=ho40, seed=sd)
        rp = [("rp_test", "main", "test", "test", tr), ("rp_oot", "main", "oot", "oot", tr),
              ("rp_heldout_test", "main", "test", "test", ho), ("rp_heldout_oot", "main", "oot", "oot", ho),
              ("rp_untouched_test", "main", "test", "untouched_test", mk.get("untouched") or []),
              ("rp_untouched_oot", "main", "oot", "untouched_oot", mk.get("untouched") or []),
              ("rp_ho40_test", "ho40", "test", "ho40_test", ho40), ("rp_ho40_oot", "ho40", "oot", "ho40_oot", ho40),
              ("rp_iex_test", "iex", "test", "iex_test", mk.get("iex") or []),
              ("rp_iex_oot", "iex", "oot", "iex_oot", mk.get("iex") or []),
              ("rp_chix_test", "chix", "test", "chix_test", mk.get("chix") or []),
              ("rp_lob12", "lob12", "test", "lob12_test", LOB12)]
        for i, (name, market, split, params, assets) in enumerate(rp):
            if assets:
                S[name] = dict(replay=True, name=name, market=market, split=split, params=params, assets=list(assets),
                               family="replay", seed=2800 + i)
                # amendment A12: the same set (same episodes) under the trade-through rule for resting orders
                S["rp_tt_" + name[3:]] = dict(S[name], name="rp_tt_" + name[3:], win_name=name, fill_rule="tt")
    return S


# A9: the simulator set each replay set is compared with (replay minus simulator, configs/v2_prereg.yaml A9c)
REPLAY_MATCH = {"rp_test": "v2_test", "rp_oot": "v2_oot", "rp_heldout_test": "v2_heldout_test",
                "rp_heldout_oot": "v2_heldout_oot", "rp_untouched_test": "v2_untouched_test",
                "rp_untouched_oot": "v2_untouched_oot", "rp_ho40_test": "v2_ho40_test", "rp_ho40_oot": "v2_ho40_oot",
                "rp_iex_test": "v2_iex_test", "rp_iex_oot": "v2_iex_oot", "rp_chix_test": "v2_chix_test",
                "rp_lob12": "v2_lob12"}


LOB12 = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]


def _draws(cfg, B, spec, kappa, env):
    """episode_draws, with the order size in shares when the set fixes it (standard benchmarks)."""
    T, q, k = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"), kappa=kappa)
    if spec.get("shares"):
        tab, a = env.tab, env.asset
        q = (float(spec["shares"]) / (tab.vd_units[a] * tab.aes[a])).float().cpu()
    return T, q, k


def make_eval_env(cfg, spec, B):
    if spec.get("replay"):                         # amendment A9b: recorded order flow instead of a flow model
        from brace.replay.replay import make_replay_env
        return make_replay_env(cfg, spec, B)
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
    full = set_name.removeprefix("fu_").removeprefix("d_") in ("e4", "e8") or set_name.startswith(("n25_", "v2_", "rp_"))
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
    if cfg.get("v2"):
        # v2: the first episodes run on a newly built simulator draw different random numbers from the later ones
        # (BRACE_N25 report, limitations). One discarded warm-up evaluation makes every real policy share the draws.
        from brace.baselines.schedules import SchedulePolicy
        evaluate(SchedulePolicy("twap", 0), env, _draws(cfg, B, spec, ks[0], env))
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
            from brace.utils.common import DEVICE
            pol = load_policy(p, dev=DEVICE, greedy=True)
        dfs = []
        for k in ks:
            draws = _draws(cfg, B, spec, k, env)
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
