"""UrgencyBench v1 (PLAN_V6_benchmark.md): the benchmark evaluator. Same logged replay as v4b/v4c/v4d/v5 (v4d_eval.py is
the reference; gate G3 checks that this file reproduces it exactly).

  python ub_eval.py TASK SETTING DRAW SHARD N TIER   -> out/BENCH/<TASK>/<SETTING>/<DRAW>/<policy>.parquet (+ .counts.json)
A run that cannot be saved there (a GlusterFS brick its name hashes to is down) is saved in the same layout under
ub_registry.FALLBACK (NFS home disk) instead; every reader looks in both (ub_registry.run_dirs). Same run, same bytes.
TASK: a key of ub_registry.TASKS.  SETTING: a14 (primary: h = 0, extrapolation rule, selling) | flat | h60 | buy.
TIER: core (TWAP, 14 AC, TWAP + SNES x 10 with clones: the frontier and the tested overlay)
      A    (schedules: VWAP, POV, AC calibrated, Obizhaeva-Wang, Cartea-Jaimungal, AC + passive/imbalance, MMM; learned
            methods, every stored seed, each with its speed-matched clone)
      B    (every other stored method of the main study, every seed, no clone)
      custom (the policy named by $UB_POLICY with its clone: any run:/trun: name, or py:<module>:<factory> for an external
            policy object with the study's policy interface, see bench/README.md)
A unit is one policy, or a learned policy with its clone; units SHARD, SHARD + N, ... are run; finished files are skipped.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ub_registry import F, TASKS, V3, fallback_dir, out_dir

KT = ("0.25", "0.5", "0.75", "1", "1.5", "2", "3")
BASE = "run:twap@qrr_s0"
OVER = [f"trun:ov_twap_snes_s{i}" for i in range(10)]
SETTINGS = {"a14": ("a14", 0.0, False), "flat": ("flat", 0.0, False), "h60": ("a14", 60.0, False),
            "buy": ("a14", 0.0, True)}
SCHED_A = ["run:vwap@qrr_s0", "run:pov@qrr_s0", "run:ac_cal@qrr_s0", "run:ow@qrr_s0", "run:cj@qrr_s0",
           "run:ac_lo_imb@qrr_s0", "mmm:3"]
LEARN_A = {"stack@qr": 10, "stack_dr@qr": 10, "brace@qrr": 5, "ppo_snes@qr": 5, "snes@qr": 5, "es@qr": 5,
           "ppo_es@qr": 5, "ac_cem@qr": 5, "ddqn_place@qr": 5, "mopo@qrr": 5, "rambo@qrr": 5}
TRUN_A = [f"w1c_ft_s{i}_it150" for i in range(10)] + [f"ov_mmm_snes_s{i}" for i in range(10)]
TIER_A_FILES = {"twap@qrr", "vwap@qrr", "pov@qrr", "ac_cal@qrr", "ow@qrr", "cj@qrr", "ac_lo_imb@qrr", *LEARN_A}


def say(*a):
    try:                                   # the log is on the shared file system too
        print(*a, flush=True)
    except OSError:
        pass


def _exists(p):
    try:
        return p.exists()
    except OSError:
        return False


def save(df, counts, name, dirs, tries=2, wait=30):
    """Write <name>.parquet (atomic: temporary file + rename) and <name>.counts.json into the first folder of `dirs` that
    takes both (a few tries each; the last folder is retried for 30 min). Never leaves a parquet without its counts."""
    last = None
    for i, d in enumerate(dirs):
        for k in range(tries if i < len(dirs) - 1 else 60):
            tmp, dst = d / f".{name}.{os.getpid()}.tmp", d / f"{name}.parquet"
            try:
                d.mkdir(parents=True, exist_ok=True)
                df.to_parquet(tmp, index=False)
                os.replace(tmp, dst)
                try:
                    (d / f"{name}.counts.json").write_text(json.dumps(counts))
                except OSError:
                    try:
                        dst.unlink()
                    except OSError:
                        pass
                    raise
                return d
            except OSError as e:
                last = e
                for f in (tmp,):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                say(f"{name}: write to {d} failed ({e.errno}), retry in {wait} s")
                time.sleep(wait)
    raise last


def units(tier):
    if tier == "core":
        return [[BASE]] + [[n, n.replace("trun:", "cloneG:")] for n in OVER] + \
               [[f"{k}:{t}"] for t in KT for k in ("ac", "acc")]
    if tier == "A":
        u = [[s] for s in SCHED_A]
        for m, k in LEARN_A.items():
            u += [[f"run:{m}_s{i}", f"cloneG:{m}_s{i}"] for i in range(k)]
        u += [[f"trun:{r}", f"cloneG:{r}"] for r in TRUN_A]
        return u
    if tier == "B":
        files = sorted(p.stem for p in (F / "checkpoints/policies").glob("*.pt"))
        return [[f"run:{s}"] for s in files if s.rsplit("_s", 1)[0] not in TIER_A_FILES]
    if tier == "custom":
        p = os.environ["UB_POLICY"]
        return [[p, f"clone:{p}"]]
    raise ValueError(tier)


def load_custom(name):
    """py:<module>:<factory> -> factory(), an object with the study's policy interface (brace.policy; see bench/README.md)."""
    import importlib
    _, mod, fac = name.split(":", 2)
    return getattr(importlib.import_module(mod), fac)()


def spec_of(task, draw, buy):
    t = TASKS[task]
    spec = json.loads(Path(t["draws"][draw]).read_text())
    assert spec["name"] == draw
    if buy:
        spec = dict(spec, name=f"{draw}_mbuy")
    return spec


def main(task, setting, draw, shard=0, n_shards=1, tier="core", B=4096):
    import harness as H
    import w2_eval  # noqa: F401  (registers mmm:<kT>)
    from brace.v3.depth import make_deep_sim_class
    from eval_deep import build_env
    t = TASKS[task]
    assert os.path.realpath(os.environ["BRACE_ROOT"]) == os.path.realpath(t["root"]), (os.environ["BRACE_ROOT"], t["root"])
    rule, h, buy = SETTINGS[setting]
    cfg = H.load_config()
    spec = spec_of(task, draw, buy)
    deepwin = Path(t["deep"]) / f"deepwin_{spec['name']}_{B}.npz"
    g = json.loads(deepwin.with_suffix(".json").read_text())
    assert g["pass"], f"window gate failed: {deepwin}"
    if os.environ.get("UB_OUT"):
        dirs = [Path(os.environ["UB_OUT"])]
    else:
        dirs = [out_dir(task, setting, draw), fallback_dir(task, setting, draw)]
    for d in dirs[:-1]:
        try:                                   # a folder whose name hashes to a down brick cannot be made: the next takes it
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    dirs[-1].mkdir(parents=True, exist_ok=True)
    out = dirs[0]

    def have(n):
        return any(_exists(d / f"{n}.parquet") for d in dirs)

    def where(n):
        return next(d / f"{n}.parquet" for d in dirs if _exists(d / f"{n}.parquet"))

    todo = [u for u in units(tier)[shard::n_shards] if not all(have(n) for n in u)]
    if not todo:
        say("nothing to do")
        return
    Base = make_deep_sim_class(H.ImpactReplaySim)

    class Sim(Base):
        def __init__(self, *a, **kw):
            super().__init__(*a, beyond=rule, **kw)

    t0 = time.time()
    env = build_env(H, cfg, spec, B, deepwin, Sim, h)
    assert env.sim.beyond == rule and env.sim.half_life == h
    kref = H.kappa_range()["k_ref"]
    H.evaluate(H.SchedulePolicy("twap", 0), env, H._draws(cfg, B, spec, kref, env))          # discarded warm-up
    say(f"{task} {setting} {draw} tier {tier} shard {shard}/{n_shards}: env + warm-up {time.time() - t0:.0f} s, "
        f"{len(todo)} units, rule={rule}, h={h}, buy={buy}, kappa={kref}")

    def run(name, pol):
        t1 = time.time()
        env.sim.n_orders, env.sim.n_deep, env.sim.n_beyond_real = 0, 0, 0
        df = H.evaluate_logged(pol, env, H._draws(cfg, B, spec, kref, env))
        df["kappa"], df["policy"], df["eval_set"], df["half_life"] = kref, name, draw, h
        df["setting"], df["side"], df["task"] = setting, "buy" if buy else "sell", task
        counts = {"orders": env.sim.n_orders, "beyond_visible": env.sim.n_deep, "beyond_record": env.sim.n_beyond_real,
                  "seconds": round(time.time() - t1, 1)}
        d = save(df, counts, name, dirs)
        say(f"{name}: mean {df.is_hs.mean():.4f} ({time.time() - t1:.0f} s)" + ("" if d == out else f" -> {d}"))

    for u in todo:
        for n in u:
            if have(n):
                continue
            if n.startswith(("cloneG:", "clone:")):
                df = pd.read_parquet(where(u[0]), columns=["hold", "T"])
                run(n, H.clone_from(np.stack(df["hold"].values), df["T"].to_numpy().astype(int).astype(str)))
            elif n.startswith("py:"):
                run(n, load_custom(n))
            else:
                run(n, H.policy_from(n, out))
    say(f"done in {time.time() - t0:.0f} s")


FS_DROP = ("Transport endpoint is not connected", "Stale file handle", "Input/output error",
           "Software caused connection abort")


if __name__ == "__main__":
    a = sys.argv[1:]
    args = (a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 0, int(a[4]) if len(a) > 4 else 1, a[5] if len(a) > 5 else "core")
    for attempt in range(90):              # the shared FUSE file system drops for minutes: wait and restart (finished
        try:                               # runs are skipped), up to 90 min; any other error is raised at once
            main(*args)
            break
        except Exception as e:             # noqa: BLE001
            if not (getattr(e, "errno", None) in (5, 103, 107, 116) or any(m in repr(e) for m in FS_DROP)) \
                    or attempt == 89:
                raise
            try:
                print(f"file system dropped ({e!r:.120}); restart {attempt + 1} in 60 s", flush=True)
            except OSError:
                pass
            import gc
            gc.collect()
            time.sleep(60)
