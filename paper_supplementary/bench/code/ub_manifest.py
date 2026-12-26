"""UrgencyBench v1: bench/tasks.json, the task manifest with file digests (sha256) and gate results.

  python ub_manifest.py [PROCS]      (reads every window and deep-book file once: run it on a compute node)

Per task: venue, assets, test days, overlap flag, and per draw the order seed and the sha256 of its spec, its registered
windows and deep windows (selling and the mirrored buy books), with the gates G2 / G-mirror; per asset the sha256 of
its deep book with G1 and the read-back of amendment 3.
"""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from ub_registry import A13, TASKS, V3

B = 4096
DAYS = {"IEX-25": A13 / "roots/u25/u25_days.json", "IEX-26": V3 / "roots/fresh_v3/fresh_days.json",
        "NQ": V3 / "roots/nq_v5/nq_days.json"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return str(p), h.hexdigest()


def gate(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def days_of(name, t):
    if "key" in t:
        p = Path(t["root"]) / "days.json"
        if p.exists():
            d = json.loads(p.read_text())
            return d["days"] if isinstance(d, dict) else d
        from ub_registry import VENUES
        return VENUES[t["key"]]["days"]
    p = DAYS.get(name)
    if p is not None and p.exists():
        d = json.loads(p.read_text())
        return d.get("days", d.get("test", d)) if isinstance(d, dict) else d
    return None


def main(procs=8):
    files, man = [], {"benchmark": "UrgencyBench v1", "plan": "PLAN_V6_benchmark.md", "amendments": [], "orders_per_draw": B,
                      "tasks": {}}
    for f in sorted(V3.glob("PLAN_V6*.sha256")):
        man["amendments" if "amend" in f.name else "plan_sha256"] = (
            man["amendments"] + [f.read_text().split()[0]] if "amend" in f.name else f.read_text().split()[0])
    nfs = Path("/users/home/s24124/ub_fallback/PLAN_V6_amend7.sha256")   # name refused by the down GlusterFS brick
    if nfs.exists():
        man["amendments"].append(nfs.read_text().split()[0])
    man["amendments"] = list(dict.fromkeys(man["amendments"]))          # amend6 has two digest files (.sha256, .md.sha256)
    for name, t in TASKS.items():
        root, deep = Path(t["root"]), Path(t["deep"])
        e = {"venue": t["venue"], "assets": list(t["assets"]), "n_days": t["days"], "days": days_of(name, t),
             "overlap": t["overlap"], "draws": {}, "deep_books": {}}
        for dr, sp in t["draws"].items():
            spec = json.loads(Path(sp).read_text())
            d = {"seed": spec.get("seed"), "spec": str(sp)}
            for side, nm in (("sell", dr), ("buy", f"{dr}_mbuy")):
                w, dw = root / f"results/replay_windows/{nm}_{B}.npz", deep / f"deepwin_{nm}_{B}.npz"
                d[side] = {"windows": str(w) if w.exists() else None, "deep_windows": str(dw) if dw.exists() else None,
                           "gate": gate(deep / f"deepwin_{nm}_{B}.json")}
                files += [p for p in (w, dw) if p.exists()]
            files.append(Path(sp))
            e["draws"][dr] = d
        for a in t["assets"]:
            p = deep / f"deep_{a}.npz"
            rb = V3 / f"out/UB_readback/{deep.name}/deep_{a}_readback.json"
            rb = rb if rb.exists() else deep / f"deep_{a}_readback.json"
            e["deep_books"][a] = {"file": str(p) if p.exists() else None, "G1": gate(deep / f"deep_{a}.json"),
                                  "readback": {k: v for k, v in (gate(rb) or {}).items() if k != "first_bad_rows"} or None}
            if p.exists():
                files.append(p)
        man["tasks"][name] = e
    with Pool(procs) as pool:
        dig = dict(pool.map(sha, sorted(set(map(str, files)))))
    for e in man["tasks"].values():
        for d in e["draws"].values():
            d["spec_sha256"] = dig[d["spec"]]
            for side in ("sell", "buy"):
                for k in ("windows", "deep_windows"):
                    d[side][k + "_sha256"] = dig.get(d[side][k]) if d[side][k] else None
        for b in e["deep_books"].values():
            b["sha256"] = dig.get(b["file"]) if b["file"] else None
    out = V3 / "bench/tasks.json"
    out.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {out}: {len(dig)} files hashed")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
