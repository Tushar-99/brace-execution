"""Final UB_results.json (25 Dec 2026): the full ub_score.py run (job 198727) with NQ-HO40 replaced by its re-scoring
after the amendment 7 reruns (job 198799; the buy-side stress runs of rp_ho were made again). Tests B1-B10 and Holm
recomputed with ub_score.py's code; the CSV written as ub_score.py writes it. Checks that only NQ-HO40's buy stress
changed."""
import json
import sys
from pathlib import Path

import pandas as pd

from ptests import holm
from ub_score import B_TASKS, LABEL

R = Path("/users/home/s24124/ub_fallback/results")
full = json.loads((R / "UB_results.json").read_text())
ho = json.loads((R / "pertask/UB_results_NQ-HO40_amend7.json").read_text())["tasks"]["NQ-HO40"]
old = full["tasks"]["NQ-HO40"]
changed = sorted(k for k in set(old) | set(ho) if old.get(k) != ho.get(k))
st_changed = sorted(k for k in old["stress"] if old["stress"][k] != ho["stress"][k])
print("NQ-HO40 keys changed:", changed, "stress settings changed:", st_changed)
assert changed == ["stress"] and st_changed == ["buy"], (changed, st_changed)
full["tasks"]["NQ-HO40"] = ho
# LNAC replacement (lnac_replacement.json): IEX-26 and NQ re-scored; only the LNAC entry may change
for t in ("IEX-26", "NQ"):
    f = R / f"pertask/UB_results_{t}_lnac.json"
    if not f.exists():
        continue
    new_t = json.loads(f.read_text())["tasks"][t]
    old_t = full["tasks"][t]
    ch = sorted(k for k in set(old_t) | set(new_t) if old_t.get(k) != new_t.get(k))
    chm = sorted(k for k in set(old_t["primary"]["methods"]) | set(new_t["primary"]["methods"])
                 if old_t["primary"]["methods"].get(k) != new_t["primary"]["methods"].get(k))
    print(t, "keys changed:", ch, "methods changed:", chm)
    assert ch in (["primary"], []) and set(chm) <= {"lnac@qr"}, (ch, chm)
    full["tasks"][t] = new_t
full["plan"] = "PLAN_V6_benchmark.md (+ amendments 1-7)"
full["note"] = ("Full run 198727 (25 Dec 18:07) with NQ-HO40 from the re-scoring 198799 after the amendment 7 reruns "
                "(only its buy-side stress changed) and IEX-26 and NQ from re-scorings after two LNAC runs were replaced "
                "(lnac_replacement.json; only the LNAC entries changed); tests recomputed with ub_score.py's code (finalize.py).")
tests = {}
for i, t in enumerate(B_TASKS):
    r = full["tasks"][t]["primary"]
    o = r["methods"]["ov_twap_snes"]
    tests[f"B{2 * i + 1}"] = {"task": t, "claim": "TWAP + SNES: frontier regret D < 0", "D": o["D"], "ci95": o["D_ci95"],
                              "p_one_sided": o["p_D_nonneg"]}
    tests[f"B{2 * i + 2}"] = {"task": t, "claim": "TWAP + SNES: CVaR95 below TWAP", "policy_cvar": o["cvar95"],
                              "comparator_cvar": r["methods"]["twap@qrr"]["cvar95"],
                              "p_one_sided": o["p_cvar_not_below_twap"]}
holm(tests)
assert tests == full["tests_B"], "tests changed"
full["tests_B"] = tests
out = Path(sys.argv[1])
out.write_text(json.dumps(full, indent=1, allow_nan=False) + "\n")
rows = []
for t, r in full["tasks"].items():
    for k, v in r.get("primary", {}).get("methods", {}).items():
        rows.append({"task": t, "method": k, "label": LABEL.get(k.replace(" clone", ""), k) + (" (clone)" if k.endswith(" clone") else ""),
                     **{c: v.get(c) for c in ("runs", "mean", "cvar95", "D", "clone_cvar95")},
                     "D_lo": v["D_ci95"][0], "D_hi": v["D_ci95"][1]})
pd.DataFrame(rows).to_csv(out.with_name(out.name.replace("results", "leaderboard").replace(".json", ".csv")), index=False)
b = ho["stress"]["buy"]["methods"]; o, w = b["ov_twap_snes"], b["twap@qrr"]
print("NQ-HO40 buy now: TWAP", round(w["mean"], 3), round(w["cvar95"], 2), "overlay", round(o["mean"], 3), round(o["cvar95"], 2),
      "D", round(o["D"], 4), [round(x, 4) for x in o["D_ci95"]])
