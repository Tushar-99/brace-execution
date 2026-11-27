"""Number of A10 DGX jobs (lists t10 ev10 fd10 fd10q) without a 'done' run record. Run in ~/brace_dgx/v2/run."""
import json
import os

n = 0
for lst in ("t10", "ev10", "fd10", "fd10q"):
    for x in open(f"logs/jobs_v2_{lst}.jsonl"):
        if not x.strip():
            continue
        j = json.loads(x)
        r = (f"results/runs/train/{j['method']}@{j['family']}_s{j['seed']}.json" if j["kind"] == "train"
             else f"results/runs/calls/{j['rid']}.json")
        try:
            n += json.load(open(r)).get("status") != "done"
        except (FileNotFoundError, ValueError):
            n += 1
print(n)
