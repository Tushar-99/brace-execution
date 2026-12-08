"""v3 W1b / W4 (PLAN_V3.md): replay evaluation on the REAL 10-level book (brace.v3.depth.DeepReplaySim), with the
policy's executed volume refilling with half-life H seconds (0 = registered replay rule inside the visible book).
Mirrors review_A13 run_eval.py (same environment rules, discarded warm-up, draws at kappa = k_ref, policy names of
harness.policy_from extended by w2_eval: run:<rid>, ac:<kT>, mmm:<kT>, ...).

  python eval_deep.py EXP SPEC_JSON POLICIES --half-life H --B 4096 --deepwin <npz>
Output: brace_v3/out/EXP/<set>/h<H>/<policy>.parquet with per-order flags deep_any (some market order went beyond the
visible levels) and beyond_real (beyond the recorded 10 levels; priced by the A14 extrapolation).
"""
import argparse
import json
import os
import subprocess
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np


def env_from_arrays(H, cfg, spec, P, win, deep, DeepSim, half_life=0, registered_visible=False):
    B = len(win["start"])
    class DeepEnv(H.ExecEnv):
        def __init__(self, tab, B, asset_idx, cfg, win, deep, seed, device, fill_rule, half_life):
            super().__init__(tab, H.ReplayFlow(), B, asset_idx, cfg, seed=seed, device=device, use_graph=False,
                             burn_in=H.BURN_IN)
            self.sim = DeepSim(tab, B, asset_idx, win, device=device, seed=seed, use_graph=True, fill_rule=fill_rule,
                               half_life=half_life, deep=deep, registered_visible=registered_visible)
            self.tab = self.sim.tab
            self.win_meta = win["meta"]

    env = DeepEnv(P["tables"], B, H.asset_indices(P, spec["assets"], B, H.DEVICE), cfg, win, deep, spec["seed"],
                  H.DEVICE, spec.get("fill_rule", "registered"), half_life)
    return env


def build_env(H, cfg, spec, B, deepwin, DeepSim, half_life=0, registered_visible=False):
    """Build the same paired ten-level replay for study runs and execution audits."""
    P = H.load_params(spec["params"], device=H.DEVICE)
    win = H.cached_windows(cfg, spec, B)
    # Keep ordinary compressed archives readable; map stored members without
    # materialising the entire multi-gigabyte depth tape in every worker.
    import zipfile
    from brace.v3.depth import npz_memmap
    with zipfile.ZipFile(deepwin) as archive:
        stored = all(archive.getinfo(k + ".npy").compress_type == zipfile.ZIP_STORED for k in ("qd", "q0d"))
    if stored:
        deep = {k: npz_memmap(deepwin, k, copy_on_write=True) for k in ("qd", "q0d")}
    else:
        with np.load(deepwin) as z:
            deep = {k: z[k] for k in ("qd", "q0d")}
    assert deep["qd"].shape[0] == len(win["t"]), "deep windows do not match the registered windows"
    return env_from_arrays(H, cfg, spec, P, win, deep, DeepSim, half_life, registered_visible)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("spec_json")
    ap.add_argument("policies")
    ap.add_argument("--half-life", type=float, default=0.0)
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--deepwin", required=True)
    ap.add_argument("--registered-visible", action="store_true",
                    help="post-hoc h=0 numerical audit using the registered walk for visible orders")
    a = ap.parse_args()
    if a.registered_visible and a.half_life != 0:
        ap.error("--registered-visible requires --half-life 0")
    import harness as H
    import w2_eval  # noqa: F401  (adds mmm:, trig:, ... to harness.policy_from)
    from brace.v3.depth import make_deep_sim_class
    cfg = H.load_config()
    spec = json.load(open(a.spec_json))
    B = a.B
    out = Path(os.environ["A13_OUT"]) / a.exp / spec["name"] / f"h{a.half_life:g}"
    if a.registered_visible:
        out = out.with_name(out.name + "_registered_visible")
    out.mkdir(parents=True, exist_ok=True)
    todo = [n for n in a.policies.split(",") if n and not (out / f"{n}.parquet").exists()]
    if not todo:
        print("nothing to do", flush=True)
        return
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    env = build_env(H, cfg, spec, B, a.deepwin, make_deep_sim_class(H.ImpactReplaySim),
                    a.half_life, a.registered_visible)
    kref = H.kappa_range()["k_ref"]
    H.evaluate(H.SchedulePolicy("twap", 0), env, H._draws(cfg, B, spec, kref, env))      # discarded warm-up
    print(f"{spec['name']}: env + warm-up {time.time() - t0:.0f} s, B={B}, h={a.half_life}, kappa={kref}", flush=True)
    counts = {}
    for n in todo:
        if (out / f"{n}.parquet").exists():
            continue
        t1 = time.time()
        pol = H.policy_from(n, out)
        env.sim.n_orders, env.sim.n_deep, env.sim.n_beyond_real = 0, 0, 0
        df = H.evaluate(pol, env, H._draws(cfg, B, spec, kref, env))
        df["visible_pricing"] = "registered_walk" if a.registered_visible else "impact_walk"
        df["deep_any"] = env.sim.ep_deep.cpu().numpy()
        df["beyond_real"] = env.sim.ep_beyond.cpu().numpy()
        df["kappa"], df["policy"], df["eval_set"], df["half_life"], df["commit"] = kref, n, spec["name"], a.half_life, commit
        counts[n] = {"orders": env.sim.n_orders, "beyond_visible": env.sim.n_deep, "beyond_real": env.sim.n_beyond_real}
        with TemporaryDirectory(dir=out) as staging:
            tmp = Path(staging)
            df.to_parquet(tmp / "episodes.parquet", index=False)
            (tmp / "counts.json").write_text(json.dumps({n: counts[n]}, indent=1))
            os.replace(tmp / "counts.json", out / f"counts_{n}.json")
            os.replace(tmp / "episodes.parquet", out / f"{n}.parquet")
        print(f"{n}: mean {df.is_hs.mean():.4f} deep_any {df.deep_any.mean():.3f} beyond_real {df.beyond_real.mean():.4f}"
              f" ({time.time() - t1:.0f} s)", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
