"""v3 W1c selection (PLAN_V3_W1c.md, Selection): validation days only.

  python w1c_select.py   -> brace_v3/out/W1c/selection.json, brace_v3/out/W1c/validation_table.csv
Reads out/W1c/dv_val/h0/<policy>.parquet (eval_deep.py on dv_val, DeepReplaySim h = 0, kappa = k_ref).
(arm, iteration): the lowest validation CVaR95 averaged over seeds 0-2; within 0.1 hs, fewer iterations, then ft.
AC-val: the lowest validation CVaR95 among TWAP and AC kT in {0.5, 1, 2, 3, 4, 6}.
CVaR95 = mean of the worst ceil(5 %) orders, per run (as every v3 analysis).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
D = V3 / "out" / "W1c" / "dv_val" / "h0"
ARMS, SEEDS, ITS = ["ft", "pr"], [0, 1, 2], list(range(25, 201, 25))
SCHED = {"TWAP": "run:twap@qrr_s0", **{f"AC kT={k}": f"ac:{k}" for k in (0.5, 1, 2, 3, 4, 6)}}


def cvar95(x):
    n = len(x)
    k = max(1, int(np.ceil(0.05 * n)))
    return float(np.sort(x)[n - k:].mean())


def main():
    rows = []
    for arm in ARMS:
        for it in ITS:
            c, m = [], []
            for s in SEEDS:
                f = D / f"trun:w1c_{arm}_s{s}_it{it}.parquet"
                x = pd.read_parquet(f, columns=["is_hs"]).is_hs.values
                c.append(cvar95(x))
                m.append(float(x.mean()))
            rows.append({"policy": f"W1c {arm}", "arm": arm, "iteration": it, "runs": len(SEEDS), "mean_hs": np.mean(m),
                         "cvar95_hs": np.mean(c), "cvar95_per_run": [round(v, 4) for v in c]})
    for lab, n in SCHED.items():
        x = pd.read_parquet(D / f"{n}.parquet", columns=["is_hs"]).is_hs.values
        rows.append({"policy": lab, "arm": "", "iteration": 0, "runs": 1, "mean_hs": float(x.mean()),
                     "cvar95_hs": cvar95(x), "cvar95_per_run": [round(cvar95(x), 4)]})
    T = pd.DataFrame(rows)
    T.to_csv(V3 / "out" / "W1c" / "validation_table.csv", index=False)
    L = T[T.arm != ""].copy()
    best = L.cvar95_hs.min()
    near = L[L.cvar95_hs <= best + 0.1].copy()
    near["arm_rank"] = near.arm.map({"ft": 0, "pr": 1})
    pick = near.sort_values(["iteration", "arm_rank"]).iloc[0]
    S = T[T.arm == ""]
    acv = S.sort_values("cvar95_hs").iloc[0]
    sel = {"arm": pick.arm, "iteration": int(pick.iteration), "val_cvar95": float(pick.cvar95_hs),
           "val_mean": float(pick.mean_hs), "lowest_val_cvar95": float(best),
           "within_0.1": [f"{r.arm}@{r.iteration}: {r.cvar95_hs:.3f}" for r in near.itertuples()],
           "ac_val": {"label": acv.policy, "policy": SCHED[acv.policy], "val_cvar95": float(acv.cvar95_hs),
                      "val_mean": float(acv.mean_hs)},
           "rule": "PLAN_V3_W1c.md Selection: lowest mean CVaR95 over seeds 0-2; within 0.1 hs fewer iterations, then ft"}
    (V3 / "out" / "W1c" / "selection.json").write_text(json.dumps(sel, indent=1))
    print(T.round(3).to_string(index=False))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
