"""v3 descriptive levels (PLAN_V3.md: W5, W2b, W1 conditions are reported as levels with day-clustered intervals).

  python levels.py NAME OUTDIR WINDOWS_NPZ      -> brace_v3/out/levels_<NAME>.csv
Per policy group: mean cost and CVaR95 (per run, averaged over runs) with day-clustered 95 % bootstrap intervals
(10,000 resamples of the set's trading days, seed 20261202). Levels side by side; no differences to TWAP.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"TWAP": ["run:twap@qrr_s0"], "AC kT=1": ["ac:1"], "AC kT=3": ["ac:3"], "AC kT=6": ["ac:6"], "MMM kT=3": ["mmm:3"],
          "BRACE": [f"run:stack@qr_s{i}" for i in range(10)], "BRACE + SNES": [f"run:ppo_snes@qr_s{i}" for i in range(5)],
          "adversarial BRACE (s0-4)": [f"run:brace@qrr_s{i}" for i in range(5)],
          "adversarial BRACE (s0-9)": [f"run:brace@qrr_s{i}" for i in range(5)] + [f"trun:brace@qrr_s{i}" for i in range(5, 10)],
          "no-adversary twin (s0-9)": [f"run:stack@qrr_s{i}" for i in range(5)] + [f"trun:stack@qrr_s{i}" for i in range(5, 10)],
          "no-adversary twin (s0-4)": [f"run:stack@qrr_s{i}" for i in range(5)],
          "W6 BRACE (CVaR-optimal prior)": [f"trun:stack@qr_w6_s{i}" for i in range(10)],
          "equal-budget BRACE": [f"trun:stack@qr_eqb_s{i}" for i in range(10)],
          "VWAP-trained BRACE": [f"trun:stack@qr_vwap_s{i}" for i in range(10)],
          "ac_cal": ["run:ac_cal@qrr_s0"], "a9_kl": ["run:a9_kl@qrr_s0"]}
_SEL = Path("/wd/users/s24124/brace_v3/out/W1c/selection.json")         # W1c (PLAN_V3_W1c.md): the selected policy
if _SEL.exists():
    import json as _json
    _s = _json.loads(_SEL.read_text())
    GROUPS["W1c BRACE (trained on the deep book)"] = [f"trun:w1c_{_s['arm']}_s{i}_it{_s['iteration']}" for i in range(10)]
for _k in ("0.5", "2", "4"):                                            # AC-val candidates (rows only where evaluated)
    GROUPS[f"AC kT={_k}"] = [f"ac:{_k}"]
R = 10000


def cvar95(x):
    n = x.shape[-1]
    k = max(1, int(np.ceil(0.05 * n)))
    return np.partition(x, n - k, axis=-1)[..., n - k:].mean(-1)


def main(name, d, winp):
    d = Path(d)
    day = np.load(winp)["meta"][:, 0].astype(int)
    days = np.unique(day)
    idx = {x: np.flatnonzero(day == x) for x in days}
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([idx[x] for x in rng.choice(days, len(days), replace=True)]) for _ in range(R)]
    rows = []
    for lab, runs in GROUPS.items():
        fs = [d / f"{r}.parquet" for r in runs]
        if not all(f.exists() for f in fs):
            continue
        X = np.stack([pd.read_parquet(f, columns=["is_hs"]).is_hs.values for f in fs]).astype(np.float64)
        bm = np.array([X[:, ix].mean() for ix in draws])
        bc = np.array([cvar95(X[:, ix]).mean() for ix in draws])
        rows.append({"policy": lab, "runs": len(runs), "orders": X.shape[1], "days": len(days),
                     "mean_hs": X.mean(), "mean_lo": np.percentile(bm, 2.5), "mean_hi": np.percentile(bm, 97.5),
                     "cvar95_hs": cvar95(X).mean(), "cvar_lo": np.percentile(bc, 2.5), "cvar_hi": np.percentile(bc, 97.5)})
    df = pd.DataFrame(rows)
    df.to_csv(Path("/wd/users/s24124/brace_v3/out") / f"levels_{name}.csv", index=False)
    print(name)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
