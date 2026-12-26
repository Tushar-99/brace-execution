"""v4b (PLAN_V4b_robustness.md): logged replay on the real 10-level book (h = 0) of TWAP, the AC grid (grid and
continuous market orders), the ten TWAP + SNES policies and their speed-matched clones (cloneG), one draw per call.

  python v4b_eval.py rp_fresh|rp_fresh2|rp_fresh3|rp_fresh4 [SHARD N]   -> out/V4B/<draw>/<policy>.parquet
SHARD N: only units SHARD, SHARD + N, ... (a unit is one schedule, or one overlay seed with its clone), finished files are
skipped. The gate of the plan (rp_fresh against the stored T20 files) is checked by v4b_report.py.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path(os.environ.get("BRACE_V3_HOME", "/wd/users/s24124/brace_v3"))
TASKS = Path("/wd/users/s24124/BRACE_v2/review_A13/tasks")
KT = ("0.25", "0.5", "0.75", "1", "1.5", "2", "3")
OVER = [f"trun:ov_twap_snes_s{i}" for i in range(10)]
BASE = "run:twap@qrr_s0"


def main(draw, shard=0, n_shards=1, B=4096):
    import harness as H
    import w2_eval  # noqa: F401
    from brace.v3.depth import make_deep_sim_class
    from eval_deep import build_env
    cfg = H.load_config()
    u25 = draw.startswith("rp_u25")                         # v4c (PLAN_V4c_new_days.md): the 97 days of 2025
    spec = json.loads((V3 / f"tasks/v4c_{draw}_spec.json" if u25 else TASKS / f"{draw}_spec.json").read_text())
    assert spec["name"] == draw
    out = V3 / ("out/V4C" if u25 else "out/V4B") / draw
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = build_env(H, cfg, spec, B, V3 / f"roots/{'u25' if u25 else 'fresh'}_deep/deepwin_{draw}_{B}.npz",
                    make_deep_sim_class(H.ImpactReplaySim), 0.0)
    kref = H.kappa_range()["k_ref"]
    H.evaluate(H.SchedulePolicy("twap", 0), env, H._draws(cfg, B, spec, kref, env))          # discarded warm-up
    print(f"{draw}: env + warm-up {time.time() - t0:.0f} s, kappa={kref}", flush=True)

    def run(name, pol):
        df = H.evaluate_logged(pol, env, H._draws(cfg, B, spec, kref, env))
        df["kappa"], df["policy"], df["eval_set"], df["half_life"] = kref, name, draw, 0.0
        tmp = out / f".{name}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out / f"{name}.parquet")
        print(f"{name}: mean {df.is_hs.mean():.4f}", flush=True)
        return df

    units = [[BASE]] + [[n, n.replace("trun:", "cloneG:")] for n in OVER] + [[f"{k}:{t}"] for t in KT for k in ("ac", "acc")]
    for u in units[shard::n_shards]:
        for n in u:
            if (out / f"{n}.parquet").exists():
                continue
            if n.startswith("cloneG:"):
                df = pd.read_parquet(out / f"{u[0]}.parquet", columns=["hold", "T"])
                run(n, H.clone_from(np.stack(df["hold"].values), df["T"].to_numpy().astype(int).astype(str)))
            else:
                run(n, H.policy_from(n, out))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
