"""Supervisor helper: write the next tail pool = every ub_submit_eval line with an unfinished run (ub_gpu_pool.py order),
minus lines that are running now in an earlier pool (claimed, no exit code, claim's job alive)."""
import os, subprocess, sys
from pathlib import Path
P = Path("/wd/users/s24124/brace_v3/logs/v6/packs")
new, raw, pools = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
alive_jobs = set(subprocess.run(["squeue", "-u", "s24124", "-h", "-o", "%A"], stdout=subprocess.PIPE, universal_newlines=True).stdout.split())
busy = set()
for pool in pools:
    lines = [x for x in (P / f"{pool}.txt").read_text().splitlines() if x.strip()]
    cl, lg = P / f"{pool}_claims", P / f"{pool}_logs"
    done = {f[:-3] for f in os.listdir(lg) if f.endswith(".rc")}
    for c in os.listdir(cl):
        if c.isdigit() and c not in done:
            try:
                job = (cl / c).read_text().split()[0]
            except (OSError, IndexError):
                job = "?"
            if job in alive_jobs or job == "?":
                busy.add(" ".join(lines[int(c) - 1].split()[1:]))
keep = [x for x in raw.read_text().splitlines() if x.strip() and " ".join(x.split()[1:]) not in busy]
new.write_text("".join(k + "\n" for k in keep))
print(f"tail pool: {len(keep)} lines ({len(busy)} running elsewhere excluded)")
