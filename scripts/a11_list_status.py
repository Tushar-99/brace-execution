"""A11: how many jobs of a list are done in the study root of BRACE_ROOT. Exit 0 if all, 1 otherwise.
  BRACE_ROOT=<root> python scripts/a11_list_status.py <list.jsonl> [--failed]"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["BRACE_ROOT"])
p = Path(sys.argv[1])
jobs = [json.loads(l) for l in open(p) if l.strip()]


def rid(j):
    if j["kind"] == "train":
        t = j.get("tag", "")
        return "train", f"{j['method']}@{j.get('family', 'qrr')}{('_' + t) if t else ''}_s{j.get('seed', 0)}"
    return "calls", j.get("rid", j.get("fn"))


def is_done(e, r):
    q = R / "results" / "runs" / e / f"{r}.json"
    try:
        return json.load(open(q)).get("status") == "done"
    except Exception:
        return False


done = [r for e, r in map(rid, jobs) if is_done(e, r)]
left = [r for e, r in map(rid, jobs) if r not in set(done)]
failed = [r for r in left if (R / "results" / "runs" / "failed" / f"{r}.json").exists()]
print(f"{p.name}: {len(done)}/{len(jobs)} done, {len(failed)} failed" + (f" ({', '.join(failed[:6])})" if failed else ""))
sys.exit(0 if not left else 1)
