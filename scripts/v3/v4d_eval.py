"""v4d (PLAN_V4d_stress.md): the v4b/v4c logged replay of the same 35 policies under one stress setting.

  python v4d_eval.py SETTING DRAW [SHARD N]  -> out/V4E/<SETTING>/<DRAW>/<policy>.parquet
SETTING: flat | thin | thick (rule beyond the ten recorded levels, h = 0) | h10 | h60 | hinf (refill half-life, A14 rule)
         | buy (mirrored windows of the draw, h = 0, A14 rule)
DRAW: rp_u25, rp_u25b, rp_u25c, rp_fresh, rp_fresh2, rp_fresh3, rp_fresh4;
      v5 (PLAN_V5_nasdaq.md): rp_nq, rp_nqb, rp_nqc (Nasdaq, BRACE_ROOT=roots/nq_v5) -> out/V5/<SETTING>/<DRAW>/, where
      SETTING a14 (h = 0, extrapolation rule) is the tested one and flat / h60 / buy are descriptive.
Units as v4b_eval (TWAP; each overlay with its clone; each schedule); finished files are skipped.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v4b_eval import BASE, KT, OVER

V3 = Path(os.environ.get("BRACE_V3_HOME", "/wd/users/s24124/brace_v3"))
TASKS = Path("/wd/users/s24124/BRACE_v2/review_A13/tasks")
SETTINGS = {"flat": ("flat", 0.0, False), "thin": ("thin", 0.0, False), "thick": ("thick", 0.0, False),
            "h10": ("a14", 10.0, False), "h60": ("a14", 60.0, False), "hinf": ("a14", math.inf, False),
            "buy": ("a14", 0.0, True),
            "a14": ("a14", 0.0, False)}          # v4d: code check (reproduces v4c); v5: the tested setting on Nasdaq


def venue(draw):
    return "u25" if draw.startswith("rp_u25") else "nq" if draw.startswith("rp_nq") else "fresh"


def spec_of(draw, buy):
    v = venue(draw)
    f = {"u25": V3 / f"tasks/v4c_{draw}_spec.json", "nq": V3 / f"tasks/v5_{draw}_spec.json"}.get(v, TASKS / f"{draw}_spec.json")
    spec = json.loads(f.read_text())
    assert spec["name"] == draw
    if buy:                                              # same orders (seed), mirrored windows (v4d_build.py)
        spec = dict(spec, name=f"{draw}_mbuy")
    return spec, v


def main(setting, draw, shard=0, n_shards=1, B=4096):
    import harness as H
    import w2_eval  # noqa: F401
    from brace.v3.depth import make_deep_sim_class
    from eval_deep import build_env
    rule, h, buy = SETTINGS[setting]
    cfg = H.load_config()
    spec, v = spec_of(draw, buy)
    deepwin = V3 / f"roots/{v}_deep/deepwin_{spec['name']}_{B}.npz"
    if buy:
        g = json.loads(deepwin.with_suffix(".json").read_text())
        assert g["pass"], f"G-mirror failed for {draw}"
    out = Path(os.environ["V4D_OUT"]) if os.environ.get("V4D_OUT") else V3 / ("out/V5" if v == "nq" else "out/V4E") / setting / draw
    out.mkdir(parents=True, exist_ok=True)
    Base = make_deep_sim_class(H.ImpactReplaySim)

    class Sim(Base):
        def __init__(self, *a, **kw):
            super().__init__(*a, beyond=rule, **kw)

    t0 = time.time()
    env = build_env(H, cfg, spec, B, deepwin, Sim, h)
    assert env.sim.beyond == rule and env.sim.half_life == h
    kref = H.kappa_range()["k_ref"]
    H.evaluate(H.SchedulePolicy("twap", 0), env, H._draws(cfg, B, spec, kref, env))          # discarded warm-up
    print(f"{setting} {draw}: env + warm-up {time.time() - t0:.0f} s, rule={rule}, h={h}, buy={buy}, kappa={kref}",
          flush=True)

    def run(name, pol):
        env.sim.n_orders, env.sim.n_deep, env.sim.n_beyond_real = 0, 0, 0
        df = H.evaluate_logged(pol, env, H._draws(cfg, B, spec, kref, env))
        df["kappa"], df["policy"], df["eval_set"], df["half_life"] = kref, name, draw, h
        df["setting"], df["side"] = setting, "buy" if buy else "sell"
        tmp = out / f".{name}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out / f"{name}.parquet")
        (out / f"{name}.counts.json").write_text(json.dumps(
            {"orders": env.sim.n_orders, "beyond_visible": env.sim.n_deep, "beyond_record": env.sim.n_beyond_real}))
        print(f"{name}: mean {df.is_hs.mean():.4f}", flush=True)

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
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:5]))
