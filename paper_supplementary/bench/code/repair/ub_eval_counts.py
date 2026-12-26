"""Integrity repair (25 Dec 2026): 188 saved runs in out/BENCH have no readable counts.json (its name falls on the
GlusterFS brick that is down). Re-run the named runs into $UB_OUT (scratch) with the same code (ub_eval.main); a cloneG
run is rebuilt from the stored base run's holdings (copied into $UB_OUT first). The re-runs are then compared with the
stored runs (counts_repair.py); the stored runs are kept and scored as before.

  UB_OUT=... python ub_eval_counts.py TASK SETTING DRAW NAME [NAME ...]
"""
import shutil
import sys
from pathlib import Path

import ub_eval
from ub_score import find

task, setting, draw, *names = sys.argv[1:]
out = Path(ub_eval.os.environ["UB_OUT"])
out.mkdir(parents=True, exist_ok=True)
U = []
names = sorted(names, key=lambda n: n.startswith("cloneG:"))   # bases first: a base that is also re-run is made before its clone
for n in names:
    if n.startswith("cloneG:"):
        base = next(b for b in ("run:" + n[7:], "trun:" + n[7:]) if find(task, setting, draw, b) is not None)
        if base not in names and not (out / f"{base}.parquet").exists():   # else the re-run base is used
            shutil.copyfile(find(task, setting, draw, base), out / f"{base}.parquet")
        U.append([base, n])
    else:
        U.append([n])
ub_eval.units = lambda t: U
ub_eval.main(task, setting, draw, 0, 1, "core")
