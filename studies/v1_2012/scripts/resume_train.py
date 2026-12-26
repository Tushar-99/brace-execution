"""Resume the training phase in priority order (headline experiments first).

The full run matrix comes from brace.exp.plan.training_jobs (unchanged). Completed runs are skipped by
run_jobs.py through the run registry; interrupted runs resume from their checkpoints.

  P0  deterministic schedules (seconds each; needed by every evaluation set)
  P1  E4/E5 headline: stack@qrr, A3, family stacks, held-out oracles (A11 and stack)
  P2  E6 artifacts, E7 belief, E8 risk, E10 prior, E11 ablations
  P3  E12 sensitivity and the second seeds of E6/E7/E8 (previously deferred for time)

Usage: python scripts/resume_train.py [--slots 1,1,1,0,0]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brace.exp.common import kappa_range  # noqa: E402
from brace.exp.plan import SCHEDULE_METHODS, training_jobs  # noqa: E402
from brace.utils.common import load_config  # noqa: E402


def rid(j):
    return f"{j['method']}@{j['family']}{('_' + j['tag']) if j['tag'] else ''}_s{j['seed']}"


def priority(j):
    e = set(j["exps"])
    if j["method"] in SCHEDULE_METHODS:
        return 0
    if "E12" in e and j["method"] == "brace":
        return 3
    if e & {"E4", "E5", "E5-oracle", "E0"}:
        return 1
    if j["seed"] >= 1 and e & {"E6", "E7", "E8"}:
        return 3 if j["seed"] == 1 and e & {"E6", "E8"} or j["seed"] == 2 else 2
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", default="1,1,1,0,0", help="one GPU id per concurrent slot")
    a = ap.parse_args()
    cfg = load_config()
    J = training_jobs(cfg, kappa_range())
    # long jobs first inside each priority level so they do not straggle at the end
    slow = ("a3", "a4", "brace", "brace_lik", "brace_know", "brace_mean", "rambo")
    slow_fam = ("hawkes", "sdhawkes", "gen")
    J.sort(key=lambda j: (priority(j), j["method"] not in slow and j["family"] not in slow_fam, j["seed"]))
    p = ROOT / "logs" / "jobs_resume.jsonl"
    with open(p, "w") as f:
        for j in J:
            f.write(json.dumps(j) + "\n")
    print(f"{len(J)} jobs in plan -> {p}", flush=True)
    subprocess.run([str(ROOT / ".venv/bin/python"), "-u", "scripts/run_jobs.py", str(p), "--gpus", a.slots,
                    "--per-gpu", "1"], cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
