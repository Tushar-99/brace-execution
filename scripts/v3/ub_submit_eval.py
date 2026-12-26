"""UrgencyBench (PLAN_V6_benchmark.md): write the evaluation shard lines of every task and submit them as packed jobs.

  python ub_submit_eval.py DEPS_JSON [--dry]
DEPS_JSON: {"G3": jobid, "<TASK>": {"dw": jobid, "mb": jobid}, ...}. Priority (nice): core a14 (tests) 0, Tier A 10,
stress 30, Tier B 50. Big-memory tasks (NQ, NQ-HO40) run 8 lines per job on the large-memory nodes; others 12 (CRYPTO,
CHIX 8) on the general nodes.
"""
import json
import subprocess
import sys
from pathlib import Path

from ub_eval import units
from ub_registry import TASKS, V3

L = V3 / "logs/v6"
PK = V3 / "code/scripts/v3/ub_pack.sbatch"
X_GEN = "n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]"
X_BIG = Path("/tmp/claude-1917/-users-home-s24124/1d75f057-7af8-41d7-94a3-4d2cae10eba7/scratchpad/v5_exclude.txt")
BIG = {"NQ", "NQ-HO40"}
PER = {"NQ": 8, "NQ-HO40": 8, "CRYPTO": 8, "CHIX": 8}
NEW = {"NQ-HO40", "BX", "PSX", "CHIX", "CRYPTO"}


def shards(task, tier):
    if tier == "core":
        return 5
    return 24 if task in BIG else 12


def lines():
    out = []                                      # (nice, task, dep_kind, line)
    for task, t in TASKS.items():
        root = t["root"]
        for dr in t["draws"]:
            plan = []
            if task in NEW:
                plan += [(0, "core", "a14", "dw"), (30, "core", "flat", "dw"), (30, "core", "h60", "dw"),
                         (30, "core", "buy", "mb")]
            if task == "IEX-26":
                plan += [(30, "core", "h60", None)]
            plan += [(10, "A", "a14", "dw" if task in NEW else None), (50, "B", "a14", "dw" if task in NEW else None)]
            for nice, tier, st, dep in plan:
                n = shards(task, tier)
                for k in range(n):
                    out.append((nice, task, dep, f"{root} ub_eval.py {task} {st} {dr} {k} {n} {tier}"))
    return out


def main(deps, dry=False):
    xb = X_BIG.read_text().strip()
    groups = {}
    for nice, task, dep, line in lines():
        groups.setdefault((nice, task, dep), []).append(line)
    (L / "packs/eval").mkdir(parents=True, exist_ok=True)
    jobs = []
    for (nice, task, dep), ls in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        per = PER.get(task, 12)
        for i in range(0, len(ls), per):
            part = ls[i:i + per]
            f = L / f"packs/eval/{task}_n{nice}_{dep}_{i // per:03d}.txt"
            f.write_text("\n".join(part) + "\n")
            d = [str(deps["G3"])] + ([str(deps[task][dep])] if dep else [])
            cmd = ["sbatch", "--parsable", "-p", "lowpr", "-x", xb if task in BIG else X_GEN, "-c", str(len(part)),
                   "-t", "1-00:00:00", f"--nice={nice}", "-d", "afterok:" + ":".join(d), "-J", f"ubE_{task}_{nice}",
                   "-o", str(L / f"eval_{task}_n{nice}_%j.out"), str(PK), str(f), str(len(part))]
            if dry:
                print(" ".join(cmd))
                continue
            j = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            jobs.append(j)
            with open(L / "jobs.txt", "a") as fh:
                fh.write(f"eval pack {j}: {task} nice {nice} dep {dep} lines {len(part)} ({f.name})\n")
    print(f"{len(jobs)} packs submitted" if not dry else "dry run")
    (L / "eval_jobs.json").write_text(json.dumps(jobs))


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()), "--dry" in sys.argv)
