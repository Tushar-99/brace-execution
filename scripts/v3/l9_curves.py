"""v3 L9: training curves of the equal-budget runs (PLAN_V3_amend4.md asks for them beside T14).

  python l9_curves.py   -> brace_v3/out/L9_training_curves.csv (seed, it, mean_hs, cvar_hs) and a summary by iteration
Parsed from the CPU training logs (ppo INFO it=... lines), the last log per seed in logs/jobs_eqb_cpu.txt.
"""
import re
from pathlib import Path

import pandas as pd

V3 = Path("/wd/users/s24124/brace_v3")
pat = re.compile(r"it=(\d+) mean_hs=([-\d.]+) cvar_hs=([-\d.]+)")
jobs = {}
for line in (V3 / "logs/jobs_eqb_cpu.txt").read_text().splitlines():
    m = re.match(r"eqb s(\d) (\d+)", line)
    if m:
        jobs[int(m.group(1))] = m.group(2)                     # the last entry per seed is the run that counts
rows = []
for s, j in sorted(jobs.items()):
    for line in (V3 / f"logs/eqb_cpu_s{s}_{j}.out").read_text().splitlines():
        m = pat.search(line)
        if m and "ppo INFO" in line:
            rows.append({"seed": s, "it": int(m.group(1)), "mean_hs": float(m.group(2)), "cvar_hs": float(m.group(3))})
df = pd.DataFrame(rows)
df.to_csv(V3 / "out/L9_training_curves.csv", index=False)
print(df.groupby("seed").it.max().to_dict())
pick = [0, 19, 50, 100, 150, 200, df.it.max()]
print(df[df.it.isin(pick)].groupby("it")[["mean_hs", "cvar_hs"]].agg(["mean", "min", "max"]).round(2).to_string())
