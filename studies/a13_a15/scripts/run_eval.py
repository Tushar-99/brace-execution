"""A13 evaluation job (PLAN.md): one environment, a list of policies, the study's warm-up and draws (as eval_job).

  python run_eval.py EXP SET POLICIES [--half-life H] [--log] [--gate] [--clone-src EXP] [--spec-json P] [--B N]

POLICIES: comma list of harness.policy_from names. Output: out/EXP/SET[/h<H>]/<name>.parquet (atomic), gate and
deep-book counts as JSON beside them. With --gate, every run:<rid> must reproduce the study's stored per-order costs
within harness.TOL, else the job stops (exit 2).
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("set_name")
    ap.add_argument("policies")
    ap.add_argument("--half-life", type=float, default=None)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--clone-src", default=None)
    ap.add_argument("--spec-json", default=None)
    ap.add_argument("--B", type=int, default=None)
    a = ap.parse_args()
    import harness as H
    cfg = H.load_config()
    spec = json.load(open(a.spec_json)) if a.spec_json else H.eval_sets(cfg)[a.set_name]
    B = a.B or cfg["eval"]["n_episodes"]
    out = H.OUT / a.exp / a.set_name
    if a.half_life is not None:
        out = out / f"h{a.half_life:g}"
    out.mkdir(parents=True, exist_ok=True)
    names = [p for p in a.policies.split(",") if p]
    todo = [n for n in names if not (out / f"{n}.parquet").exists()]
    if not todo:
        print("nothing to do", flush=True)
        return
    t0 = time.time()
    env = H.make_env(cfg, spec, B, a.half_life)
    kref = H.kappa_range()["k_ref"]
    H.evaluate(H.SchedulePolicy("twap", 0), env, H._draws(cfg, B, spec, kref, env))     # discarded warm-up
    print(f"{a.set_name}: env + warm-up {time.time() - t0:.0f} s, B={B}, half_life={a.half_life}", flush=True)
    clone_dir = (H.OUT / a.clone_src / a.set_name) if a.clone_src else out
    gate, deep = {}, {}
    for n in todo:
        if (out / f"{n}.parquet").exists():
            continue
        t1 = time.time()
        pol = H.policy_from(n, clone_dir)
        if hasattr(env.sim, "n_deep"):
            env.sim.n_orders, env.sim.n_deep = 0, 0
        draws = H._draws(cfg, B, spec, kref, env)
        df = H.evaluate_logged(pol, env, draws) if a.log else H.evaluate(pol, env, draws)
        df["kappa"] = kref
        df["policy"] = n
        df["eval_set"] = a.set_name
        if a.half_life is not None:
            df["half_life"] = a.half_life
            deep[n] = {"orders": env.sim.n_orders, "beyond_visible": env.sim.n_deep}
        if a.gate and n.startswith("run:") and a.half_life is None:
            ref = H.stored_costs(a.set_name, n[4:])
            if ref is None:
                gate[n] = {"pass": False, "reason": "no stored file"}
            else:
                d = float(np.abs(df.is_hs.values.astype(np.float64) - ref.is_hs.values.astype(np.float64)).max())
                same = bool((df.asset.values == ref.asset.values).all()) and bool(np.allclose(df["T"], ref["T"]))
                gate[n] = {"max_abs_diff_hs": d, "same_assets_and_T": same, "pass": d <= H.TOL and same}
            if not gate[n]["pass"]:
                (out / f"gate_FAIL_{os.getpid()}.json").write_text(json.dumps(gate, indent=1))
                print(f"GATE FAILED {n}: {gate[n]}", flush=True)
                sys.exit(2)
        tmp = out / f".{n}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out / f"{n}.parquet")
        print(f"{a.set_name} {n}: mean_hs={df.is_hs.mean():.4f} ({time.time() - t1:.0f} s)"
              + (f" gate {gate[n]['max_abs_diff_hs']:.2e}" if n in gate else ""), flush=True)
    if gate:
        (out / f"gate_{os.getpid()}.json").write_text(json.dumps(gate, indent=1))
    if deep:
        (out / f"deep_{os.getpid()}.json").write_text(json.dumps(deep, indent=1))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
