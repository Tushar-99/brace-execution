"""X1 (PLAN_X1.md): task lists for run_pool.sbatch. python x1_tasks.py -> tasks/x1/{A,B,C,K}_*.txt"""
from pathlib import Path
A = Path("/wd/users/s24124/BRACE_v2/review_A13")
TD = A / "tasks" / "x1"
FR, EX = str(A / "roots" / "fresh"), str(A / "roots" / "ext")
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
REF = ["run:twap@qrr_s0", "run:vwap@qrr_s0", "run:pov@qrr_s0", "run:a9_kl@qrr_s0", "run:cj@qrr_s0", "run:ac_cal@qrr_s0"]
LEARN = ["stack@qr", "brace@qrr", "ppo_snes@qr", "ddqn_place@qr", "a3@qrr", "stack@qrr"]
GROUPS = [REF, [f"ac:{k:g}" for k in GRID[:6]], [f"ac:{k:g}" for k in GRID[6:]]] + \
         [[f"run:{m}_s{s}" for s in range(5)] for m in LEARN]
CLONES = [[f"cloneG:{m}_s{s}" for s in range(5)] for m in ("ppo_snes@qr", "stack@qr")]
CELLS = {  # cell: (root, B, stage)
    "rp_fresh": (FR, 4096, "A"), "rp_fresh_buy": (FR, 4096, "A"),
    "rp_fresh_large": (FR, 4096, "A"), "rp_fresh_buy_large": (FR, 4096, "A"),
    "rp_fresh_long": (FR, 2048, "B"), "rp_fresh_long_buy": (FR, 2048, "B"),
    "rp_fresh_long_large": (FR, 2048, "B"), "rp_fresh_long_buy_large": (FR, 2048, "B"),
    "rp_crypto": (EX, 2048, "C"), "rp_crypto_buy": (EX, 2048, "C")}
DEEP = {"rp_fresh_large", "rp_fresh_buy_large", "rp_fresh_long_large", "rp_fresh_long_buy_large", "rp_crypto",
        "rp_crypto_buy"}
lines = {"A": [], "B": [], "C": [], "KA": [], "KB": [], "KC": []}
for c, (root, B, st) in CELLS.items():
    spec = f"--spec-json {TD / (c + '.json')} --B {B}"
    for g in GROUPS:
        lines[st].append(f"{root} X1 {c} {','.join(g)} --log {spec}")
    if c in DEEP:
        for g in GROUPS:
            lines[st].append(f"{root} X1 {c} {','.join(g)} --half-life 0 {spec}")
    for g in CLONES:
        lines["K" + st].append(f"{root} X1 {c} {','.join(g)} {spec}")
for k, L in lines.items():
    per = 6
    for i in range(0, len(L), per):
        (TD / f"{k}_{i // per:02d}.txt").write_text("\n".join(L[i:i + per]) + "\n")
    print(k, len(L), "tasks")
