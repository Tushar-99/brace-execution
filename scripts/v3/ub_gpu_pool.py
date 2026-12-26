"""UrgencyBench (PLAN_V6 amendment 5): write the GPU pool of the given tasks: every ub_submit_eval line with at least one
unfinished run, tier A first, then the stress settings, then Tier B.

  python ub_gpu_pool.py POOL_FILE TASK [TASK ...]
"""
import os
import sys
from pathlib import Path

from ub_eval import units
from ub_registry import has_run
from ub_submit_eval import lines

ORDER = {10: 0, 0: 0, 30: 1, 50: 2}
pool, tasks = Path(sys.argv[1]), set(sys.argv[2:])
keep = []
for nice, task, dep, line in lines():
    if task not in tasks:
        continue
    _, _, t, setting, draw, k, n, tier = line.split()
    todo = [u for u in units(tier)[int(k)::int(n)] if not all(has_run(t, setting, draw, x) for x in u)]
    if todo:
        keep.append((ORDER[nice], line, sum(len(u) for u in todo)))
keep.sort(key=lambda x: x[0])
tmp = pool.with_name(pool.name + ".tmp")
tmp.write_text("\n".join(x[1] for x in keep) + "\n")
os.replace(tmp, pool)
print(len(keep), "lines,", sum(x[2] for x in keep), "runs to do")
