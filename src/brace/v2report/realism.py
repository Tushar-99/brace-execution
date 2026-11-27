"""BRACE v2 realism by day (docs/DESIGN.md 2.5): for every test and later-test day and every stock of the universe,
the real event stream of that day against queue-reactive simulators calibrated (a) on that single day, (b) on the
pooled period (test or later test) and (c) on the pooled training period. Distances as in E1 (brace.eval.fidelity:
scale-free Wasserstein-1 of log inter-event times, best-queue sizes, imbalance, 10-s and 60-s mid-price moves, sizes;
L1 of event-type shares; discriminator AUC), in the spirit of LOB-Bench (Nagy et al. 2025) and Get Real (Vyetrenko
et al. 2019). Output: results/v2/realism_days.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from brace.data.lobster import load_events
from brace.eval import fidelity as FD
from brace.sim.factory import load_params, make_env
from brace.utils.common import RESULTS, get_logger, run_record

log = get_logger("v2.realism")


def real_day(tk, day_index, K):
    ev, _, _ = load_events(tk, day=day_index)
    sub = ev[(ev["day"] == day_index) & (ev["tix"] >= 0)]
    t = sub["t"].values
    a = sub["aes_d"].values
    w = sub["w_d"].values
    return {"dt": np.r_[0.0, np.diff(t)], "j": sub["tix"].values, "v": sub["su"].values, "b1": sub["q0"].values / a,
            "a1": sub[f"q{K}"].values / a, "pref": (sub["pref_pre"].values + sub["dpref"].values) / w, "t": t}


def v2_realism_days(cfg, seconds: float = 300.0, B: int = 64):
    days = [(i, d) for i, d in enumerate(cfg["data"]["days"]) if d["split"] in ("test", "oot")]
    assets = cfg["data"]["assets"]
    rows = []
    for i, d in days:
        variants = {"single day": load_params(f"day_{d['date']}"), "pooled period": load_params(d["split"]),
                    "training period": load_params("train")}
        for a, tk in enumerate(assets):
            K = variants["single day"]["tables"].K
            rs = FD.concat_streams([real_day(tk, i, K)])
            for name, P in variants.items():
                env = make_env("qr", P, cfg, [tk], B, seed=71 + a)
                rl = int(P["tables"].event_rate[a].item() * seconds * 2.5) + 1024
                sim = FD.concat_streams(FD.sim_stream(env, seconds, rl))
                dd = FD.distances(rs, sim, 4 * K + 2)
                dd["disc_auc"] = FD.discriminator_auc(rs, sim)
                dd.update({"date": d["date"], "split": d["split"], "asset": tk, "calibration": name})
                rows.append(dd)
                log.info(f"realism {d['date']} {tk} {name}: {dd}")
    out = RESULTS / "v2"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "realism_days.csv", index=False)
    run_record("calls", "v2_realism_days", cfg, "done", {"n": len(rows)})
