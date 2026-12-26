"""UrgencyBench v1: scorecard of one policy on every task where it has been replayed (tier custom of ub_eval.py).

  python ub_scorecard.py POLICY [TASK ...]   -> out/BENCH/scorecards/<POLICY>.json and a markdown table on stdout
POLICY is the name given to ub_eval.py ($UB_POLICY), e.g. py:mypkg.agents:make or trun:ov_twap_snes_s0. The frontier (TWAP
and the 14 AC schedules) comes from the task's core runs; statistics as ub_score.py (Definition 1, day bootstrap).
"""
import json
import sys

from ub_registry import TASKS, V3
from ub_score import FRONT, analyse, find


def card(policy, tasks):
    res = {"policy": policy, "tasks": {}}
    for t in tasks:
        names = FRONT + [policy, f"clone:{policy}"]
        if not all(find(t, "a14", d, n) for d in TASKS[t]["draws"] for n in names):
            res["tasks"][t] = "not run"
            continue
        groups = {("twap@qrr" if n == FRONT[0] else n): [i] for i, n in enumerate(names)}
        r = analyse(t, "a14", names, groups)
        m, c = r["methods"][policy], r["methods"][f"clone:{policy}"]
        res["tasks"][t] = {"mean": m["mean"], "cvar95": m["cvar95"], "cvar95_ci95": m["cvar95_ci95"], "D": m["D"],
                           "D_ci95": m["D_ci95"], "below_frontier": m["D_ci95"][1] < 0, "clone_cvar95": c["cvar95"],
                           "twap_mean": r["methods"]["twap@qrr"]["mean"], "twap_cvar95": r["methods"]["twap@qrr"]["cvar95"],
                           "best_schedule_cvar95": r["methods"][r["best_schedule_by_cvar"]]["cvar95"]}
    return res


if __name__ == "__main__":
    pol, tasks = sys.argv[1], sys.argv[2:] or list(TASKS)
    res = card(pol, tasks)
    d = V3 / "out/BENCH/scorecards"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pol.replace('/', '_')}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"| task | mean | CVaR95 | D [95%] | clone CVaR95 | TWAP CVaR95 |\n|---|---|---|---|---|---|")
    for t, v in res["tasks"].items():
        if isinstance(v, str):
            print(f"| {t} | {v} | | | | |")
            continue
        print(f"| {t} | {v['mean']:.2f} | {v['cvar95']:.2f} | {v['D']:.3f} [{v['D_ci95'][0]:.3f}, {v['D_ci95'][1]:.3f}] | "
              f"{v['clone_cvar95']:.2f} | {v['twap_cvar95']:.2f} |")
