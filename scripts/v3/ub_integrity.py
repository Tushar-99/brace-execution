"""UrgencyBench: integrity scan of every saved run before scoring (the shared file system dropped during the runs).
Each out/BENCH/<TASK>/<SETTING>/<DRAW>/<name>.parquet (and each run in the fallback folder, ub_registry.FALLBACK) must decode, hold one row per order of the draw (4,096), finite
costs, the policy and draw it is named after, and have its counts.json (next to it or, when that name is on the down brick, in
the fallback store from a re-run that reproduces the stored run).

  python ub_integrity.py [PROCS]   -> out/UB_integrity.json; exit 2 if any file fails (listed)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ub_registry import FALLBACK, V3

B = V3 / "out/BENCH"


def check(p):
    p = Path(p)
    try:
        df = pd.read_parquet(p, columns=["is_hs", "policy", "eval_set"])
        ok_rows = len(df) == 4096
        ok_fin = bool(np.isfinite(df.is_hs.to_numpy()).all())
        ok_name = bool((df.policy == p.stem).all()) and bool((df.eval_set == p.parent.name).all())
        ok_counts = p.with_name(p.name[:-8] + ".counts.json").exists()
        if not ok_counts and p.is_relative_to(B):        # counts name on the down brick: the counts of a re-run that
            q = FALLBACK / p.relative_to(B)               # reproduces the stored run, placed in the fallback store
            ok_counts = q.with_name(q.name[:-8] + ".counts.json").exists()   # (runs/counts_repair.py)
        ok = ok_rows and ok_fin and ok_name and ok_counts
        return rel(p), ok, {"rows": len(df), "finite": ok_fin, "name": ok_name, "counts": ok_counts}
    except Exception as e:                                   # noqa: BLE001
        return rel(p), False, {"error": repr(e)[:300]}


def rel(p):
    return str(p.relative_to(B)) if p.is_relative_to(B) else "FALLBACK/" + str(p.relative_to(FALLBACK))


if __name__ == "__main__":
    files = sorted(str(p) for p in B.glob("*/*/*/*.parquet")) + sorted(str(p) for p in FALLBACK.glob("*/*/*/*.parquet"))
    both = {p[len(str(B)):] for p in files if p.startswith(str(B))} & {p[len(str(FALLBACK)):] for p in files
                                                                      if p.startswith(str(FALLBACK))}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        res = pool.map(check, files, chunksize=16)
    bad = {f: d for f, ok, d in res if not ok}
    out = {"files": len(res), "in_fallback": sum(f.startswith("FALLBACK/") for f, _, _ in res),
           "in_both": sorted(both), "pass": not bad, "failed": bad}
    (V3 / "out/UB_integrity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"files": len(res), "in_fallback": out["in_fallback"], "in_both": len(both), "failed": len(bad)}),
          flush=True)
    for f, d in list(bad.items())[:50]:
        print(f, d)
    sys.exit(0 if not bad else 2)
