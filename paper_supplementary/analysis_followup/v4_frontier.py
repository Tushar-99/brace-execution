"""Frontier regret D (the paper's Definition 1; a13stats.frontier_D) of TWAP + SNES on the real 10-level book, h = 0.

  analyse_D(load, draws, seed) -> D of the seed-averaged (mean, CVaR95) against the AC schedules of PLAN_V4b (TWAP, AC kT
  0.25-3) for three frontiers: grid orders, continuous orders, both. The frontier is rebuilt inside every day resample.
  python v4_frontier.py   -> out/V4B_frontier_posthoc.json (fresh days; post hoc, after R1-R3)
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
from a13stats import frontier_D  # noqa: E402
from brace.stats.cluster_bootstrap import day_bootstrap  # noqa: E402
from ptests import cvar95  # noqa: E402
from v4b_report import AC, NAMES, NEW, ix, load  # noqa: E402

FR = {"grid": [0] + [NAMES.index(n) for n in AC if n.startswith("ac:")],
      "continuous": [0] + [NAMES.index(n) for n in AC if n.startswith("acc:")],
      "both": [0] + [NAMES.index(n) for n in AC]}


def analyse_D(loader, draws, seed, R=10000):
    C, M, BC, BM = [], [], [], []
    for s in draws:
        X, day = loader(s)
        m, c = day_bootstrap(X, day, seed, R)
        C.append(cvar95(X)); M.append(X.mean(1)); BC.append(c); BM.append(m)
    C, M, BC, BM = (np.mean(v, 0) for v in (C, M, BC, BM))
    out = {"draws": list(draws)}
    for who in ("over", "clone"):
        pm, pc, bm, bc = M[ix[who]].mean(), C[ix[who]].mean(), BM[:, ix[who]].mean(1), BC[:, ix[who]].mean(1)
        for f, j in FR.items():
            d, ok = frontier_D(pm, pc, M[j], C[j])
            b = np.array([frontier_D(bm[r], bc[r], BM[r, j], BC[r, j]) for r in range(R)])
            out[f"{who}|{f}"] = {"D": float(d), "frontier_mean": float(pm - d), "mean": float(pm), "cvar95": float(pc),
                                 "reachable": bool(ok), "ci95": [float(np.percentile(b[:, 0], q)) for q in (2.5, 97.5)],
                                 "p_one_sided": float((b[:, 0] >= 0).mean()), "share_unreachable": float(1 - b[:, 1].mean())}
    return out


if __name__ == "__main__":
    from v4b_report import V3
    res = {"status": "post hoc, computed after R1-R3 were known", "new_draws": analyse_D(load, NEW, 20261220),
           "all_four_draws": analyse_D(load, ("rp_fresh",) + NEW, 20261220)}
    (V3 / "out/V4B_frontier_posthoc.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
