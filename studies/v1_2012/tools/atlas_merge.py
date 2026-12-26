"""Merge atlas JSON-lines files (tools/data_atlas.py, tools/crypto_atlas.py; one or more parts) into one CSV.
  python -I tools/atlas_merge.py OUT.csv IN1.jsonl [IN2.jsonl ...]     (later files win for the same key)"""
import csv
import json
import sys

rows = {}
for p in sys.argv[2:]:
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("_empty"):
            rows[r["_key"]] = r
keys = []
for r in rows.values():
    for k in r:
        if k not in keys and not k.startswith("_"):
            keys.append(k)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
    for k in sorted(rows):
        w.writerow(rows[k])
print(f"wrote {sys.argv[1]}: {len(rows)} rows, {sum(1 for r in rows.values() if r.get('error'))} with errors")
