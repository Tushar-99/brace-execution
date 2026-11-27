#!/bin/bash
# A12: runs scripts/a12_replay_feeder.py every 5 minutes (n65, light: JSON reads, squeue, sbatch) until every evr job of
# the four fill-calibrated roots is done, or until /wd/users/s24124/BRACE_A12/logs/FEEDER_STOP exists.
#   setsid nohup bash scripts/a12_feeder.sh >> /wd/users/s24124/BRACE_A12/logs/a12_feeder.log 2>&1 < /dev/null &
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_A12
cd $F || exit 1
all_done() {
  python3 - <<'PY'
import json, sys
from pathlib import Path
A = Path("/wd/users/s24124/BRACE_A12")
for ds in ("main", "nas40", "iex", "chix"):
    p = A / ds / "logs" / "jobs_a12_evr.jsonl"
    if not p.exists():
        sys.exit(1)
    for x in open(p):
        if not x.strip():
            continue
        rid = json.loads(x)["rid"]
        try:
            if json.load(open(A / ds / "results" / "runs" / "calls" / f"{rid}.json")).get("status") != "done":
                sys.exit(1)
        except Exception:
            sys.exit(1)
PY
}
while [ ! -f $A/logs/FEEDER_STOP ]; do
  timeout 600 python3 scripts/a12_replay_feeder.py
  all_done && { echo "$(date '+%F %T') every evr job done, feeder ends"; break; }
  sleep 300
done
