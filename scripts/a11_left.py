"""A11 on the DGX: number of jobs not done yet over every DGX list of every dataset (run from ~/brace_dgx/a11; plain
python3, no project imports). A dataset not pushed yet counts 100000, a list not written yet (evaluation lists before
the calibration) 1000.  python3 code/scripts/a11_left.py [--detail]"""
import json
import sys
from pathlib import Path

V = Path.home() / "brace_dgx" / "a11"
LISTS = ["d", "c1", "c2", "tA", "tB", "tC", "ev", "evx", "fd"]


def rid(j):
    if j["kind"] == "train":
        t = j.get("tag", "")
        return "train", f"{j['method']}@{j.get('family', 'qrr')}{('_' + t) if t else ''}_s{j.get('seed', 0)}"
    return "calls", j.get("rid", j.get("fn"))


def done(R, e, r):
    try:
        return json.load(open(R / "results" / "runs" / e / f"{r}.json")).get("status") == "done"
    except Exception:
        return False


total, detail = 0, []
for ds in ("iex", "chix", "nas40"):
    R = V / "roots" / ds
    if not (R / "READY").exists():
        total += 100000
        detail.append(f"{ds}: not pushed")
        continue
    parts = []
    for l in LISTS:
        p = R / "logs" / f"jobs_a11_{l}.jsonl"
        if not p.exists():
            total += 1000
            parts.append(f"{l} -")
            continue
        jobs = [json.loads(x) for x in open(p) if x.strip()]
        n = sum(1 for j in jobs if not done(R, *rid(j)))
        total += n
        parts.append(f"{l} {len(jobs) - n}/{len(jobs)}")
    detail.append(f"{ds}: " + " | ".join(parts))
print(total)
if "--detail" in sys.argv:
    print("\n".join(detail))
