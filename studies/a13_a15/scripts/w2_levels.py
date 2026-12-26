"""Levels table (mean cost and CVaR95, hs) of every method on every data set, for the paper and the talk:
2026 fresh days (sell, buy), the 11 development sets (sell; 11-set average), the untouched 2025 days (sell, buy).

  w2_levels.py   -> out/W2_levels.json      {row: {dataset: [mean, cvar] | null}}

Learned methods: per-seed values averaged over seeds (as everywhere in the paper). Fresh sell uses the confirmatory
runs (plain BRACE: all ten seeds); fresh buy uses the extension runs (plain BRACE: seeds 0-4).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

A = S.A13
O = A / "out"
K18 = A / "out_k18"


def lv(p):
    x = pd.read_parquet(p, columns=["is_hs"]).is_hs.to_numpy(np.float64)
    m, c = S.wstats(x, np.ones((1, len(x))))
    return float(m[0]), float(c[0])


def avg(paths):
    if not paths or not all(p.exists() for p in paths):
        return None
    v = [lv(p) for p in paths]
    return [round(float(np.mean([a for a, _ in v])), 4), round(float(np.mean([b for _, b in v])), 4)]


DEV = json.load(open(O / "W2_dev_results.json"))["methods"]
ACC = json.load(open(K18 / "F3ACC_results.json"))["acc"]


def dev(key):
    v = DEV.get(key)
    return None if (v is None or v.get("missing")) else [round(v["mean"], 4), round(v["cvar"], 4)]


def seeds(prefix, n, suffix=""):
    return [f"{prefix}_s{k}{suffix}" for k in range(n)]


# row: (label, group, fresh-sell files, fresh-buy files, dev key, u25 names)
FS, FB = K18 / "E5" / "rp_fresh", O / "X1" / "rp_fresh_buy"
WF = O / "W2F"
ROWS = [
    ("plain BRACE policy", "BRACE", [FS / f"run:{n}.parquet" for n in seeds("stack@qr", 10)],
     [FB / f"run:{n}.parquet" for n in seeds("stack@qr", 5)], "plain BRACE (stack@qr, 10 seeds)", ["run:" + n for n in seeds("stack@qr", 10)]),
    ("BRACE + SNES", "BRACE", [FS / f"run:{n}.parquet" for n in seeds("ppo_snes@qr", 5)],
     [FB / f"run:{n}.parquet" for n in seeds("ppo_snes@qr", 5)], "BRACE + SNES", ["run:" + n for n in seeds("ppo_snes@qr", 5)]),
    ("triggered BRACE (selected variant)", "BRACE", [WF / "rp_fresh" / f"trig:stack@qr_s{k}:6.parquet" for k in range(5)],
     [WF / "rp_fresh_buy" / f"trig:stack@qr_s{k}:6.parquet" for k in range(5)], "trig:stack@qr:6",
     [f"trig:stack@qr_s{k}:6" for k in range(5)]),
    ("TWAP (= VWAP on this task)", "schedule", [FS / "run:twap@qrr_s0.parquet"], [FB / "run:twap@qrr_s0.parquet"], "TWAP", ["run:twap@qrr_s0"]),
    ("POV", "schedule", [O / "X1/rp_fresh/run:pov@qrr_s0.parquet"], [FB / "run:pov@qrr_s0.parquet"], None, ["run:pov@qrr_s0"]),
    ("Cartea--Jaimungal", "schedule", [O / "X1/rp_fresh/run:cj@qrr_s0.parquet"], [FB / "run:cj@qrr_s0.parquet"], None, ["run:cj@qrr_s0"]),
    ("AC, calibrated", "schedule", [FS / "run:ac_cal@qrr_s0.parquet"], [FB / "run:ac_cal@qrr_s0.parquet"], "AC (calibrated)", ["run:ac_cal@qrr_s0"]),
    ("KL-robust AC", "schedule", [FS / "run:a9_kl@qrr_s0.parquet"], [FB / "run:a9_kl@qrr_s0.parquet"], "KL-robust AC", ["run:a9_kl@qrr_s0"]),
    ("AC grid, $\\kappa T=3$", "schedule", [FS / "ac:3.parquet"], [FB / "ac:3.parquet"], "ac:3", ["ac:3"]),
    ("AC grid, $\\kappa T=6$", "schedule", [FS / "ac:6.parquet"], [FB / "ac:6.parquet"], "ac:6", ["ac:6"]),
    ("continuous AC, $\\kappa T=6$", "schedule", "acc:6", None, "acc:6", ["acc:6"]),
    ("continuous AC, $\\kappa T=32$", "schedule", "acc:32", None, "acc:32", ["acc:32"]),
    ("adaptive AC, AIM ($\\kappa T=3$, $\\theta=6$)", "adaptive", [WF / "rp_fresh/trigacaim:3:6.parquet"],
     [WF / "rp_fresh_buy/trigacaim:3:6.parquet"], "trigacaim:3:6", ["trigacaim:3:6"]),
    ("stop-loss AC ($\\kappa T=3$, $\\theta=6$)", "adaptive", [WF / "rp_fresh/trigac:3:6.parquet"],
     [WF / "rp_fresh_buy/trigac:3:6.parquet"], "trigac:3:6", ["trigac:3:6"]),
    ("imbalance-tilted TWAP", "adaptive", [WF / "rp_fresh/imbtw:0.5.parquet"], [WF / "rp_fresh_buy/imbtw:0.5.parquet"],
     "imbtw:0.5", ["imbtw:0.5"]),
    ("MMM dynamic CVaR, $\\kappa T=3$", "cvar", [WF / "rp_fresh/mmm:3.parquet"], [WF / "rp_fresh_buy/mmm:3.parquet"], "mmm:3", ["mmm:3"]),
    ("MMM dynamic CVaR, $\\kappa T=4$", "cvar", [WF / "rp_fresh/mmm:4.parquet"], [WF / "rp_fresh_buy/mmm:4.parquet"], "mmm:4", ["mmm:4"]),
    ("MMM static, $\\kappa T=4$", "cvar", [WF / "rp_fresh/mmmexp:4.parquet"], [WF / "rp_fresh_buy/mmmexp:4.parquet"], "mmmexp:4", ["mmmexp:4"]),
    ("MMM static, $\\kappa T=6$", "cvar", [WF / "rp_fresh/mmmexp:6.parquet"], [WF / "rp_fresh_buy/mmmexp:6.parquet"], "mmmexp:6", ["mmmexp:6"]),
]
res = {"columns": ["fresh_sell", "fresh_buy", "dev_sell", "u25_sell", "u25_buy"], "rows": []}
for lab, grp, fs, fb, dk, un in ROWS:
    fresh_sell = ([round(ACC[fs]["mean"], 4), round(ACC[fs]["cvar"], 4)] if isinstance(fs, str) else avg(fs))
    res["rows"].append({"label": lab, "group": grp,
                        "fresh_sell": fresh_sell, "fresh_buy": avg(fb) if fb else None, "dev_sell": dev(dk) if dk else None,
                        "u25_sell": avg([O / "W2U/rp_u25" / f"{n}.parquet" for n in un]),
                        "u25_buy": avg([O / "W2U/rp_u25_buy" / f"{n}.parquet" for n in un])})
(O / "W2_levels.json").write_text(json.dumps(res, indent=1))
for r in res["rows"]:
    print(f"{r['label'][:40]:40s}", *[("    --      " if r[c] is None else f"{r[c][0]:5.2f}/{r[c][1]:6.2f}") for c in res["columns"]])
