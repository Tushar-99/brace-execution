"""Which registered-event rows of one asset do a task's replay windows use? (amendment 3 follow-up: are read-back
failures inside any replayed window?)  python ub_rows_used.py TASK ASSET BAD_JSON"""
import json
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from brace.replay.replay import BURN_IN
from ub_registry import TASKS
from ub_build import reg_dir
from ub_registry import VENUES

task, asset, badf = sys.argv[1:4]
t = TASKS[task]
v = VENUES[t["key"]]
bad = json.load(open(badf))
f = f"{reg_dir(v)}/events_{asset}.parquet"
split = pq.read_table(f, columns=["split"]).column("split")
tt = pq.read_table(f, columns=["t"]).column("t").to_numpy()
res = {"task": task, "asset": asset, "rows_bad": bad["rows_bad"], "draws": {}}
for dr, sp in t["draws"].items():
    spec = json.loads(open(sp).read())
    A = len(spec["assets"]); ai = spec["assets"].index(asset)
    keep = np.flatnonzero(pc.equal(split, spec["split"]).to_numpy())
    tk = tt[keep]; o = np.argsort(tk, kind="stable"); tk, frow = tk[o], keep[o]
    for side, nm in (("sell", dr), ("buy", dr + "_mbuy")):
        with np.load(t["root"] / f"results/replay_windows/{nm}_4096.npz") as z:
            meta = z["meta"]
        used = []
        for b in range(len(meta)):
            if b % A != ai:
                continue
            w0 = meta[b, 1] - BURN_IN
            i0 = int(np.searchsorted(tk, w0)); n = int(meta[b, 2])
            used.append(frow[i0:i0 + n])
        used = np.unique(np.concatenate(used)) if used else np.array([], int)
        # the bad rows: first 10 listed + contiguous block assumption checked against rows_bad
        lo = min(bad["first_bad_rows"]); hi = lo + bad["rows_bad"]
        hit = int(((used >= lo) & (used < hi)).sum())
        res["draws"][nm] = {"rows_used": int(len(used)), "bad_block": [lo, hi], "bad_rows_used": hit}
print(json.dumps(res, indent=1))
