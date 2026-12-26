"""PLAN_V6 amendment 5, gate G3c: compare GPU runs with CPU runs of the same task, draw, setting and policy.

  python ub_g3c_compare.py GPU_DIR [GPU_DIR ...]   GPU_DIR = out/UB_G3c/<gpu type>/<TASK>/[<SETTING>/]<DRAW>
  -> out/UB_G3c/G3c_<gpu type>.json per task: every run within 1e-3 hs per order and 1e-5 in holdings (amendment 2)
CPU references, first found: out/V5/<SETTING>/<DRAW> (NQ), out/BENCH/<TASK>/<SETTING>/<DRAW>,
out/UB_G3c/cpu/<TASK>/<SETTING>/<DRAW> (and the round-1 folder out/UB_G3c/cpu/<TASK>/<DRAW> for a14).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")


def refdir(task, setting, draw, name):
    for d in [V3 / "out/V5" / setting / draw] * (task == "NQ") + [V3 / "out/BENCH" / task / setting / draw,
                                                                 V3 / "out/UB_G3c/cpu" / task / setting / draw] + \
            [V3 / "out/UB_G3c/cpu" / task / draw] * (setting == "a14"):
        if (d / f"{name}.parquet").exists():
            return d
    return None


res = {}
for g in sys.argv[1:]:
    g = Path(g)
    if g.parts[-2] in ("a14", "flat", "h60", "buy"):
        gpu, task, setting, draw = g.parts[-4], g.parts[-3], g.parts[-2], g.parts[-1]
    else:
        gpu, task, setting, draw = g.parts[-3], g.parts[-2], "a14", g.parts[-1]
    r = res.setdefault(gpu, {}).setdefault(f"{task} {setting}", {"draw": draw, "runs": {}, "missing_reference": []})
    for p in sorted(g.glob("*.parquet")):
        n = p.stem
        d = refdir(task, setting, draw, n)
        if d is None:
            r["missing_reference"].append(n)
            continue
        a, b = pd.read_parquet(p), pd.read_parquet(d / f"{n}.parquet")
        dc = float(np.abs(a.is_hs.to_numpy() - b.is_hs.to_numpy()).max())
        dh = float(np.abs(np.stack(a.hold.values) - np.stack(b.hold.values)).max())
        r["runs"][n] = {"reference": str(d.relative_to(V3)), "orders": len(a), "max_abs_cost_diff": dc,
                        "max_abs_hold_diff": dh, "mean_gpu": float(a.is_hs.mean()), "mean_cpu": float(b.is_hs.mean()),
                        "pass": bool(len(a) == len(b) == 4096 and dc <= 1e-3 and dh <= 1e-5)}
for gpu, tasks in res.items():
    for t, r in tasks.items():
        r["pass"] = bool(r["runs"]) and all(x["pass"] for x in r["runs"].values())
    out = V3 / f"out/UB_G3c/G3c_{gpu}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(tasks)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, indent=1) + "\n")
    tmp.replace(out)
    for t, r in tasks.items():
        print(gpu, t, "PASS" if r["pass"] else "FAIL", {n: (round(x["max_abs_cost_diff"], 7), x["max_abs_hold_diff"], x["pass"])
                                                         for n, x in r["runs"].items()}, "no ref:", r["missing_reference"])
