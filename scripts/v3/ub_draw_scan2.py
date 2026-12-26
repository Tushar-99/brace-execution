"""UrgencyBench: CPU-class fingerprint of every saved run (amendment 6). The order sizes (q_frac, float32) of a draw are the
same for every run of it up to 1 float32 step on AVX2/AVX-512 nodes; on AVX-only nodes (no AVX2/FMA: Xeon E5-2630,
n101-n112) they differ by up to 8 steps. Per draw (task, draw, side), the reference is a run whose host is known from the
pool logs to be AVX2/AVX-512; every run is classified against it, and the classification is checked against every run whose
host is known.
Amendment 7: buy groups with no logged AVX2/AVX-512 host are referenced to the sell side of the same draw; exit 2 if any run
is AVX-only, any group has no reference, or any fingerprint disagrees with a logged host.

  python ub_draw_scan2.py OUT_JSON PROCS LOG_DIR [LOG_DIR ...]
"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ub_eval import units
from ub_registry import TASKS
from ub_score import find

SETTINGS = {"a14": ("core", "A", "B"), "flat": ("core",), "h60": ("core",), "buy": ("core",)}
AVX_ONLY = {f"n{i}" for i in range(101, 113)}


def hosts_from_logs(dirs):
    """(task, setting, draw, name) -> host, from pool line, helper and overlap logs (host on the start line; runs on ': mean' lines)."""
    h = {}
    for d in dirs:
        for f in Path(d).glob("*.out"):
            host = key = None
            try:
                text = f.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for line in text:
                m = re.match(r"^(n\d+)\S* \S+ \S+ job \S+ (?:try \d+|helper|step overlap) root=\S+ (?:ub_eval\.py )?(\S+) (\S+) (\S+) ",
                             line)     # pool lines; helper jobs and overlap steps (25 Dec) log the same way
                if m:
                    host, key = m.group(1), m.groups()[1:]
                    continue
                m = re.match(r"^(\S+): mean ", line)
                if m and key:
                    h[(*key, m.group(1))] = host
    return h


def hosts_from_packs(v6):
    """Earlier packs (ub_pack.sbatch): host on the first line of logs/v6/*.out (pack=...), per-line logs in <pack>.logs/."""
    h = {}
    for f in sorted(Path(v6).glob("*.out")):
        try:
            first = f.read_text(errors="replace").split("\n", 1)[0]
        except OSError:
            continue
        m = re.match(r"^(n\d+)\S* .* pack=(\S+) ", first)
        if not m:
            continue
        host, pack = m.group(1), Path(m.group(2))
        try:
            lines = [x for x in pack.read_text().splitlines() if x.strip()]
        except OSError:
            continue
        for k, line in enumerate(lines, 1):
            a = line.split()
            if len(a) < 5 or a[1] != "ub_eval.py":
                continue
            try:
                text = (pack.parent / f"{pack.name}.logs" / f"{k}.out").read_text(errors="replace").splitlines()
            except OSError:
                continue
            for x in text:
                mm = re.match(r"^(\S+): mean ", x)
                if mm:
                    h[(a[2], a[3], a[4], mm.group(1))] = host
    return h


def ulps(a, b):
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    return np.abs(ia - ib)


def load(job):
    task, st, draw, n = job
    p = find(task, st, draw, n)
    if p is None:
        return job, None, None
    f = pd.read_parquet(p, columns=["asset", "T", "q_frac"])
    return job, str(p), (f.asset.to_numpy().astype(str), f["T"].to_numpy(), f.q_frac.to_numpy())


if __name__ == "__main__":
    out_json, procs, logdirs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    host = hosts_from_packs("/wd/users/s24124/brace_v3/logs/v6")
    host.update(hosts_from_logs(logdirs))
    jobs = []
    for task, t in TASKS.items():
        for st, tiers in SETTINGS.items():
            names = [x for tier in tiers for u in units(tier) for x in u]
            jobs += [(task, st, draw, n) for draw in t["draws"] for n in names]
    with Pool(procs) as pool:
        data = pool.map(load, jobs, chunksize=32)
    groups = {}
    for (task, st, draw, n), p, v in data:
        if p is not None:
            groups.setdefault((task, draw, st == "buy"), []).append(((task, st, draw, n), p, v))
    res, summ = {"runs": {}, "refs": {}}, {"runs": 0, "avx_only": 0, "known_host": 0, "host_disagree": [], "no_ref": []}
    refs = {}
    for g, items in groups.items():
        good = [x for x in items if host.get(x[0]) and host[x[0]] not in AVX_ONLY]
        if good:
            refs[g] = good[0]
    for g, items in groups.items():
        # amendment 7: a buy group without a run on a logged AVX2/AVX-512 host takes the sell-side reference of the same
        # draw (the same orders); a group with no reference at all is a failure (listed in no_ref), never left unchecked
        ref = refs.get(g) or (refs.get((g[0], g[1], False)) if g[2] else None)
        if ref is None:
            summ["no_ref"].append(list(map(str, g)))
            continue
        res["refs"][str(g)] = {"run": "/".join(ref[0]), "host": host[ref[0]], "from_sell_side": g not in refs}
        for k, p, (a, T, q) in items:
            same = bool((a == ref[2][0]).all() and (T == ref[2][1]).all())
            u = ulps(q, ref[2][2])
            cls = "avx_only" if (u > 1).any() else "avx2_512"
            hk = host.get(k)
            res["runs"]["/".join(k)] = {"file": p, "asset_T_same": same, "max_ulp": int(u.max()), "rows_gt1": int((u > 1).sum()),
                                        "class": cls, "host": hk}
            summ["runs"] += 1
            summ["avx_only"] += cls == "avx_only"
            if hk:
                summ["known_host"] += 1
                if (hk in AVX_ONLY) != (cls == "avx_only"):
                    summ["host_disagree"].append(["/".join(k), hk, cls])
    summ["by_task_setting"] = {}
    for k, v in res["runs"].items():
        ts = "/".join(k.split("/")[:2])
        s = summ["by_task_setting"].setdefault(ts, [0, 0])
        s[0] += 1
        s[1] += v["class"] == "avx_only"
    with open(out_json, "w") as fh:
        json.dump({"summary": summ, **res}, fh, indent=1)
    print(json.dumps({k: (v if k != "host_disagree" else v[:20]) for k, v in summ.items()}, indent=1))
    sys.exit(2 if summ["avx_only"] or summ["no_ref"] or summ["host_disagree"] else 0)
