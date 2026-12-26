"""UrgencyBench: finished runs per task, setting and tier (out/BENCH/<TASK>/<SETTING>/<DRAW>/<name>.parquet)."""
import re
from ub_eval import units
from ub_registry import TASKS, V3, has_run
from ub_submit_eval import lines

B = V3 / "out/BENCH"
tot = {}
for nice, task, dep, line in lines():
    _, _, t, st, dr, k, n, tier = line.split()
    if int(k):                                    # one entry per (task, setting, draw, tier)
        continue
    names = [x for u in units(tier) for x in u]
    d = B / t / st / dr
    done = sum((d / f"{re.sub('[:/]', '_', x)}.parquet").exists() or has_run(t, st, dr, x) for x in names)
    key = (t, st, tier)
    a, b = tot.get(key, (0, 0))
    tot[key] = (a + done, b + len(names))
g = [0, 0]
for (t, st, tier), (a, b) in sorted(tot.items()):
    g[0] += a; g[1] += b
    print(f"{t:8s} {st:5s} {tier:4s} {a:5d}/{b:5d}")
print("total", g)
