"""Helper for a long UrgencyBench pool line (25 Dec 2026): runs a disjoint part of the line's unfinished units, last
units first, so the line's own process (first units first) and its helpers meet in the middle. Same code (ub_eval.main),
same draws, same saving; only who computes which unit changes. Runs already saved by anyone are skipped (have()).

  python ub_eval_part.py TASK SETTING DRAW SHARD NSHARDS TIER J M     (helper J of M)
"""
import sys
import time

import ub_eval
from ub_registry import has_run

task, setting, draw, k, n, tier, j, m = sys.argv[1:9]
k, n, j, m = int(k), int(n), int(j), int(m)
todo = [u for u in ub_eval.units(tier)[k::n] if not all(has_run(task, setting, draw, x) for x in u)]
mine = todo[::-1][j::m]
print(f"helper {j}/{m} of {task} {setting} {draw} {k}/{n} {tier}: {len(todo)} units unfinished, mine {mine}", flush=True)
if not mine:
    sys.exit(0)
ub_eval.units = lambda t: mine                      # main() then works on exactly these units
for attempt in range(90):                           # as ub_eval's __main__: wait out file-system drops
    try:
        ub_eval.main(task, setting, draw, 0, 1, tier)
        break
    except Exception as e:                          # noqa: BLE001
        if not (getattr(e, "errno", None) in (5, 103, 107, 116) or any(s in repr(e) for s in ub_eval.FS_DROP)) \
                or attempt == 89:
            raise
        print(f"file system dropped ({e!r:.120}); restart {attempt + 1} in 60 s", flush=True)
        time.sleep(60)
