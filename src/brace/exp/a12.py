"""Amendment A12 (configs/v2_prereg.yaml): fill-calibrated simulators and the trade-through replay rule.

Study roots (scripts/a12_make_roots.py), per dataset <ds> in main, iex, chix, nas40; source = the main study or the A11
root of the dataset:
  /wd/users/s24124/BRACE_A12/<ds>        fill-calibrated study: the source's data and simulators (links) plus
                                         data/processed/fill_eta.json; the 64 methods of A11 trained again with the same
                                         code, settings and seeds; simulator sets and the replay sets under both rules
  /wd/users/s24124/BRACE_A12/<ds>_orig   the source's own policies, kappa range and replay windows (links), evaluated on
                                         the replay sets under the trade-through rule (rp_tt_*)
Lists of a fill-calibrated root (logs/jobs_a12_<l>.jsonl; order inside each = priority):
  pr  (cluster CPU) replay probes: TWAP with every child order a limit sell at level L = 1, 2, 3 on the training stocks,
      training and validation days, registered and trade-through rules -> results/a12/probe_replay_<split>_<rule>.json
  f   (DGX) fit_job per training family (f2: the unseen families gen, knn, abm, run next to the training): for every
      training stock, eta such that the L1 probe's limit fill rate on the training-period simulator equals the
      trade-through replay's on the training days (bisection, common random numbers)
  g   (DGX) assemble_job phase train: data/processed/fill_eta.json of the training families (stocks without a fit take
      the family's median), the probes on the training- and validation-period QR / QR-R simulators with and without the
      calibration, behaviour prior and kappa range refit on the calibrated QR-R simulator (same code)
  g2  (DGX) assemble_job phase all: fill_eta.json of every family (same values for the training families), then the
      evaluation lists
  tA tB tC (DGX) training (brace.exp.a11.lists_pre); ev (DGX) simulator sets; fd (DGX) fills on v2_test
  evr (cluster CPU) replay sets under both rules; fr fills on rp_test and rp_tt_test
Lists of an _orig root: evo (cluster CPU) rp_tt_* sets; fro fills on rp_tt_test; chk the registered rp_test for two
policies (must reproduce the source's stored episodes).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

from brace.exp import a11 as A11
from brace.exp import v2 as V
from brace.utils.common import CKPT, DATA_PROC, LOGS, RESULTS, get_logger, load_config, run_record, save_json

log = get_logger("a12")
TRAIN_FAMS = ["qr", "qrr", "hawkes", "sdhawkes", "mdqr"]      # families the 64 methods train on
OTHER_FAMS = ["gen", "knn", "abm"]                            # unseen families (e5 sets)
FAMS = TRAIN_FAMS + OTHER_FAMS
PROBE_B = int(os.environ.get("A12_TEST_PROBE_B", 2048))        # registered: 2048 (the override is for code tests only)
PROBE_SEED = 12012
LEVELS = (1, 2, 3)
N_BISECT = int(os.environ.get("A12_TEST_N_BISECT", 10))        # registered: 10
A12_DIR = RESULTS / "a12"
SIM_SETS = V.PRIMARY + V.PERTURB + V.SHIFTS + ["v2_val"] + V.UNSEEN          # priority order
FILL_SETS_RP = ["rp_test", "rp_tt_test"]


def _call(job_id, fn, module="brace.exp.a12", **kw):
    return {"kind": "call", "module": module, "fn": fn, "kwargs": kw, "rid": job_id}


def is_main(cfg):
    return not (cfg.get("v2") or {}).get("a11_dataset")


MAIN_RP = A11.REPLAY + ["rp_untouched_test", "rp_untouched_oot"]      # main study: its own stocks and the untouched ones


def replay_sets(cfg):
    """Registered replay sets of the source study used in A12 (main: the four primary sets and the untouched stocks'
    two; an A11 dataset: its four). The main study's other-venue replay sets are covered by the A11 datasets' A12."""
    from brace.exp.evaluation import eval_sets
    S = eval_sets(cfg)
    R = [n for n in (MAIN_RP if is_main(cfg) else A11.REPLAY) if n in S]
    assert R and all(tt(n) in S for n in R), R
    return R


def tt(name):
    return "rp_tt_" + name[3:]


# ------------------------------------------------------------------ probes
def _draws(cfg):
    from brace.exp.common import episode_draws
    return episode_draws(cfg, PROBE_B, PROBE_SEED)


def _per_asset(df, frame):
    d = df.assign(lim=frame["vol_lim"].cpu().numpy(), posted=frame["vol_posted_lim"].cpu().numpy())
    out = {}
    for a, g in list(d.groupby("asset")) + [("ALL", d)]:
        po = float(g.posted.sum())
        out[a] = {"n": int(len(g)), "posted": po, "fill": float(g.lim.sum()) / max(po, 1e-9),
                  "cost_hs": float(g.is_hs.mean())}
    return out


def probe_replay_job(cfg, split: str, rule: str):
    """Replay probes (cluster CPU, BRACE_DEVICE=cpu) -> results/a12/probe_replay_<split>_<rule>.json."""
    from brace.baselines.schedules import SchedulePolicy
    from brace.exp.a10 import FillTap
    from brace.exp.common import evaluate
    from brace.replay.replay import ReplayEnv, episode_windows
    from brace.sim.factory import asset_indices, load_params
    from brace.utils.common import DEVICE
    out = A12_DIR / f"probe_replay_{split}_{rule}.json"
    if out.exists():
        return
    tr = list(cfg["data"]["train_assets"])
    P = load_params("train", device=DEVICE)
    T, q, k = _draws(cfg)
    win = episode_windows({"market": "main", "split": split}, tr, PROBE_B, T, cfg["data"]["K"], seed=PROBE_SEED + 77)
    res = {"split": split, "rule": rule, "B": PROBE_B, "seed": PROBE_SEED, "assets": tr, "device": DEVICE}
    for L in LEVELS:
        env = ReplayEnv(P["tables"], PROBE_B, asset_indices(P, tr, PROBE_B, DEVICE), cfg, win, seed=PROBE_SEED,
                        device=DEVICE, fill_rule=rule)
        tap = FillTap(env)
        df = evaluate(SchedulePolicy("twap", L), env, (T, q, k))
        res[f"L{L}"] = _per_asset(df, tap.frame())
        log.info(f"replay probe {split}/{rule} L{L}: fill {res[f'L{L}']['ALL']['fill']:.4f}")
    A12_DIR.mkdir(parents=True, exist_ok=True)
    save_json(res, out)


class SimProbe:
    """Probe environment on one simulator family and period; fill_eta None = the uncalibrated simulator (unchanged
    code path), else a tensor over the tables' stocks that can be changed in place between evaluations."""

    def __init__(self, cfg, family, params, eta, dev="cuda"):
        from brace.baselines.schedules import SchedulePolicy
        from brace.exp.a10 import FillTap
        from brace.exp.common import evaluate
        from brace.sim.factory import load_params, make_env
        self.cfg, self.evaluate, self.SP = cfg, evaluate, SchedulePolicy
        P = load_params(params, device=dev)
        self.names = list(P["tables"].names)
        tr = list(cfg["data"]["train_assets"])
        self.env = make_env(family, P, cfg, tr, PROBE_B, seed=PROBE_SEED, device=dev, artifacts={"fill_eta": eta})
        self.tap = FillTap(self.env)
        self.draws = _draws(cfg)
        evaluate(SchedulePolicy("twap", 0), self.env, self.draws)        # discarded warm-up (as eval_job)

    def fills(self, L=1):
        df = self.evaluate(self.SP("twap", L), self.env, self.draws)
        return _per_asset(df, self.tap.frame())


def fit_job(cfg, family: str):
    """eta per training stock for one simulator family (DGX) -> results/a12/fit_<family>.json."""
    out = A12_DIR / f"fit_{family}.json"
    if out.exists():
        return
    t0 = time.time()
    tgt = json.load(open(A12_DIR / "probe_replay_train_tt.json"))["L1"]
    from brace.sim.factory import load_params
    names = list(load_params("train")["tables"].names)
    tr = list(cfg["data"]["train_assets"])
    ids = torch.tensor([names.index(a) for a in tr], device="cuda")
    eta = torch.ones(len(names), device="cuda")
    pr = SimProbe(cfg, family, "train", eta)
    f1 = pr.fills(1)
    target = torch.tensor([tgt[a]["fill"] for a in tr], device="cuda")
    at1 = torch.tensor([f1[a]["fill"] for a in tr], device="cuda")
    capped = at1 <= target                                   # the simulator fills no more than the replay: eta = 1
    lo, hi = torch.zeros(len(tr), device="cuda"), torch.ones(len(tr), device="cuda")
    hist = []
    for it in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        eta[ids] = torch.where(capped, torch.ones_like(mid), mid)
        f = pr.fills(1)
        fv = torch.tensor([f[a]["fill"] for a in tr], device="cuda")
        above = fv > target
        hi = torch.where(above, mid, hi)
        lo = torch.where(above, lo, mid)
        hist.append({"eta": mid.tolist(), "fill": fv.tolist()})
    fin = torch.where(capped, torch.ones_like(lo), 0.5 * (lo + hi))
    eta[ids] = fin
    res = {"family": family, "target": "probe_replay_train_tt L1", "B": PROBE_B, "seed": PROBE_SEED,
           "pooled": float(fin.median()), "assets": {}, "history": hist}
    fit = {L: pr.fills(L) for L in LEVELS}
    for i, a in enumerate(tr):
        res["assets"][a] = {"eta": float(fin[i]), "capped": bool(capped[i]), "target_L1": float(target[i]),
                            "fill_L1_uncal_eta1": float(at1[i]),
                            **{f"fill_L{L}_fit": fit[L][a]["fill"] for L in LEVELS}}
    res["ALL"] = {f"fill_L{L}_fit": fit[L]["ALL"]["fill"] for L in LEVELS}
    res["time_sec"] = time.time() - t0
    A12_DIR.mkdir(parents=True, exist_ok=True)
    save_json(res, out)
    log.info(f"fit {family}: pooled eta {res['pooled']:.3f}, {int(capped.sum())} capped, {res['time_sec']:.0f}s")


def assemble_job(cfg, phase: str = "train"):
    """phase train: fill_eta.json of the training families, the simulator probe checks, behaviour prior and kappa range
    on the calibrated QR-R; phase all: fill_eta.json of every family, then the evaluation lists."""
    from brace.exp.sim_experiments import fit_prior_job
    fams = TRAIN_FAMS if phase == "train" else FAMS
    fits = {f: json.load(open(A12_DIR / f"fit_{f}.json")) for f in fams}
    cal = {"eta": {f: {"assets": {a: v["eta"] for a, v in fits[f]["assets"].items()}, "pooled": fits[f]["pooled"]}
                   for f in fams},
           "target": "results/a12/probe_replay_train_tt.json (L1)", "written": time.strftime("%F %T")}
    p = DATA_PROC / "fill_eta.json"
    old = json.load(open(p)) if p.exists() else None
    if old is None or set(old["eta"]) != set(fams):
        if old is not None:
            assert all(old["eta"][f] == cal["eta"][f] for f in old["eta"]), "fill calibration changed"
        tmp = p.with_name(f".fill_eta.{os.getpid()}.tmp")
        json.dump(cal, open(tmp, "w"), indent=1)
        tmp.replace(p)
    if phase == "all":
        write_lists(lists_eval(cfg))
        print("A12_EVAL_LISTS", flush=True)
        return
    chk = A12_DIR / "check_sim.json"
    if not chk.exists():
        from brace.sim.factory import fill_eta_tensor, load_params
        res = {}
        for fam in ("qr", "qrr"):
            for params in ("train", "val"):
                for use in (False, True):
                    eta = fill_eta_tensor(cfg, fam, load_params(params)["tables"], "cuda") if use else None
                    pr = SimProbe(cfg, fam, params, eta)
                    res[f"{fam}_{params}_{'cal' if use else 'uncal'}"] = {f"L{L}": pr.fills(L) for L in LEVELS}
        save_json(res, chk)
    if not (RESULTS / "prior" / "kappa_range.json").exists():
        print(fit_prior_job(cfg), flush=True)
    print("A12_CALIB_DONE", flush=True)


# ------------------------------------------------------------------ lists
def _chunks(dst, name, rids, n, prefix="x"):
    for i in range(0, len(rids), n):
        dst.append(_call(f"eval_{name}_{prefix}{i // n}", "eval_job", module="brace.exp.evaluation", set_name=name,
                         rids=rids[i:i + n], tag=f"{prefix}{i // n}"))


def _fills(name, rids, tag):
    return _call(f"a12fills_{name}_{tag}", "fills_job", module="brace.exp.a10", set_name=name, rids=rids, tag=tag)


def lists_pre(cfg):
    L = A11.lists_pre(cfg)
    pr = [_call(f"a12_probe_{sp}_{ru}", "probe_replay_job", split=sp, rule=ru)
          for sp in ("train", "val") for ru in ("tt", "registered")]
    f = [_call(f"a12_fit_{fam}", "fit_job", family=fam) for fam in TRAIN_FAMS]
    f2 = [_call(f"a12_fit_{fam}", "fit_job", family=fam) for fam in OTHER_FAMS]
    g = [_call("a12_assemble", "assemble_job", phase="train")]
    g2 = [_call("a12_assemble_all", "assemble_job", phase="all")]
    return {"pr": pr, "f": f, "f2": f2, "g": g, "g2": g2, "tA": L["tA"], "tB": L["tB"], "tC": L["tC"]}


def lists_eval(cfg):
    allp = A11.all_rids()
    ev, evr = [], []
    for name in SIM_SETS:
        _chunks(ev, name, allp, 2 if name == "e5_knn" else 8)
    R = replay_sets(cfg)
    for name in R:                                   # trade-through first (the calibration's reference), then registered
        _chunks(evr, tt(name), allp, 16)
    for name in R:
        _chunks(evr, name, allp, 16)
    fd = [_fills("v2_test", A11.FILL_POL, "p0")]
    fr = [_fills(n, A11.FILL_POL, "p0") for n in FILL_SETS_RP]
    return {"ev": ev, "fd": fd, "evr": evr, "fr": fr}


def lists_orig(cfg):
    allp = A11.all_rids()
    evo = []
    for name in replay_sets(cfg):
        _chunks(evo, tt(name), allp, 16, prefix="o")
    chk = [_call("eval_rp_test_chk", "eval_job", module="brace.exp.evaluation", set_name="rp_test",
                 rids=["twap_l1@qrr_s0", "brace@qrr_s0"], tag="chk")]
    return {"evo": evo, "fro": [_fills("rp_tt_test", A11.FILL_POL, "o0")], "chk": chk}


def write_lists(L, prefix="jobs_a12"):
    LOGS.mkdir(parents=True, exist_ok=True)
    for k, v in L.items():
        with open(LOGS / f"{prefix}_{k}.jsonl", "w") as fh:
            for j in v:
                fh.write(json.dumps(j) + "\n")
        print(k, len(v), flush=True)


if __name__ == "__main__":
    cfg = load_config()
    a12 = (cfg.get("v2") or {}).get("a12_role")
    assert a12 in ("fill", "orig"), "not an A12 study root (set BRACE_ROOT)"
    cmd = sys.argv[1]
    if cmd == "lists_pre":
        assert a12 == "fill"
        write_lists(lists_pre(cfg))
    elif cmd == "lists_calib":                 # rewrite only the calibration lists (f, f2, g, g2)
        assert a12 == "fill"
        L = lists_pre(cfg)
        write_lists({k: L[k] for k in ("f", "f2", "g", "g2")})
    elif cmd == "lists_orig":
        assert a12 == "orig"
        write_lists(lists_orig(cfg))
    else:
        sys.exit(f"unknown command {cmd}")
