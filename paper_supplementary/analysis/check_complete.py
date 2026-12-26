"""List every expected X1/X2/K18 output that is missing (expected = the policy names in the task files)."""
import glob, sys
from pathlib import Path
A = Path("/wd/users/s24124/BRACE_v2/review_A13")
groups = {"X1": ["tasks/x1/A_0*.txt", "tasks/x1/B_0*.txt", "tasks/x1/C_0*.txt", "tasks/x1/KA_0*.txt", "tasks/x1/KB_0*.txt",
                 "tasks/x1/KC_0*.txt", "tasks/x1/A_h0grid.txt"],
          "X2": ["tasks/x2/part1.txt", "tasks/x2/part2_a21.txt", "tasks/x2/part2_a27.txt"],
          "K18": ["tasks/k18/runs.txt", "tasks/k18/clones.txt", "tasks/k18/runs_h60.txt", "tasks/k18/clones_h0.txt"]}
bad = 0
retry = []
for g, pats in groups.items():
    exp = miss = 0
    out = A / ("out_k18" if g == "K18" else "out")
    for pat in pats:
        for f in sorted(glob.glob(str(A / pat))):
            for line in open(f):
                t = line.split()
                if len(t) < 4:
                    continue
                exp_, set_, pols = t[1], t[2], t[3].split(",")
                sub = ""
                if "--half-life" in t:
                    h = float(t[t.index("--half-life") + 1]); sub = f"h{h:g}"
                d = out / exp_ / set_ / sub
                for p in pols:
                    exp += 1
                    if not (d / f"{p}.parquet").exists():
                        miss += 1
                        retry.append(" ".join([t[0], t[1], t[2], p] + t[4:]))
                        if miss <= 12:
                            print(f"  MISSING {g}: {exp_}/{set_}/{sub}/{p}")
    print(f"{g}: {exp - miss}/{exp} present")
    bad += miss
if "--write" in sys.argv:
    open(sys.argv[sys.argv.index("--write") + 1], "w").write("\n".join(retry) + ("\n" if retry else ""))
sys.exit(1 if bad else 0)
