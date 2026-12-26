"""Merge the per-task ub_score.py outputs (results/pertask/UB_results_<TASK>.json) into one UB_results file, with the
tests B1-B10 and Holm computed exactly as in ub_score.py's __main__ (same code path: ptests.holm). Each task's scoring
depends only on its own runs (bootstrap seeded per call), so the merge must equal the single full run (checked after).

  python merge_pertask.py OUT_JSON
"""
import json
import sys
from pathlib import Path

from ptests import holm
from ub_score import B_TASKS, R, SEED

D = Path("/users/home/s24124/ub_fallback/results/pertask")
res = {"plan": "PLAN_V6_benchmark.md (+ amendments 1-6)", "seed": SEED, "resamples": R, "tasks": {}}
for t in ("IEX-25", "IEX-26", "NQ", "NQ-HO40", "BX", "PSX", "CHIX", "CRYPTO"):
    r = json.loads((D / f"UB_results_{t}.json").read_text())
    assert r["seed"] == SEED and r["resamples"] == R and list(r["tasks"]) == [t], t
    res["tasks"][t] = r["tasks"][t]
tests = {}
for i, t in enumerate(B_TASKS):
    r = res["tasks"].get(t, {}).get("primary")
    if r is None:
        continue
    o = r["methods"]["ov_twap_snes"]
    tests[f"B{2 * i + 1}"] = {"task": t, "claim": "TWAP + SNES: frontier regret D < 0", "D": o["D"], "ci95": o["D_ci95"],
                              "p_one_sided": o["p_D_nonneg"]}
    tests[f"B{2 * i + 2}"] = {"task": t, "claim": "TWAP + SNES: CVaR95 below TWAP", "policy_cvar": o["cvar95"],
                              "comparator_cvar": r["methods"]["twap@qrr"]["cvar95"],
                              "p_one_sided": o["p_cvar_not_below_twap"]}
if tests:
    holm(tests)
res["tests_B"] = tests
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
print(json.dumps(tests, indent=1))
