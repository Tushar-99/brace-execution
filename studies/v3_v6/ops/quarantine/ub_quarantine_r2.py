"""Amendment 6: move AVX-only runs (and clones built from them) to ub_fallback/quarantine_avx_only/ (copy, verify, unlink)."""
import hashlib, json, os, sys, time
from pathlib import Path
scan = json.load(open(sys.argv[1]))
Q = Path("/users/home/s24124/ub_fallback/quarantine_avx_only/round2_20261225")   # second scan, after all runs; round 1 kept
bad = {k: v for k, v in scan["runs"].items() if v["class"] == "avx_only"}
for k, v in list(scan["runs"].items()):                      # clones whose base run is AVX-only
    t, st, dr, n = k.split("/", 3)
    if n.startswith("cloneG:") and k not in bad:
        for b in ("run:", "trun:"):
            if f"{t}/{st}/{dr}/{b}{n[7:]}" in bad:
                bad[k] = dict(v, reason="clone of AVX-only base")
log = {"moved": [], "failed": []}
for k, v in sorted(bad.items()):
    t, st, dr, n = k.split("/", 3)
    src = Path(v["file"]); dst_dir = Q / t / st / dr; dst_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for s in (src, src.with_name(src.name[:-8] + ".counts.json")):
        if not s.exists():
            continue
        d = dst_dir / s.name
        for k2 in range(5):
            try:
                data = s.read_bytes(); d.write_bytes(data)
                assert hashlib.sha256(d.read_bytes()).digest() == hashlib.sha256(data).digest()
                s.unlink(); break
            except (OSError, AssertionError) as e:
                if k2 == 4:
                    ok = False; log["failed"].append([str(s), repr(e)[:120]])
                time.sleep(10)
    (log["moved"] if ok else log["failed"]).append(k) if ok else None
json.dump({"n_selected": len(bad), "clones_of_bad_base": sum("reason" in v for v in bad.values()), **log},
          open(Q / "quarantine_log.json", "w"), indent=1)
print(len(bad), "selected;", len(log["moved"]), "moved;", len(log["failed"]), "failures;",
      sum("reason" in v for v in bad.values()), "clones of AVX-only bases")
