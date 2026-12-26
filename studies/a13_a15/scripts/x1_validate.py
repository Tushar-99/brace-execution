"""X1 (PLAN_X1.md) check of the buy-side mirror, independent of ReplaySim.

Takes a logged run of a market-order schedule on the MIRRORED windows (run_eval.py --log: child sizes per decision)
and prices the same child orders as BUY orders on the ORIGINAL (unmirrored) windows with a separate implementation:
at decision k (time 20 + k T / N) the book is the recorded state after the last event at or before that time; a buy
of size s walks the ask queues at prices pref + (i + 1/2), the rest beyond the K visible levels at pref + K + 1/2
(LOBSim's rule, mirrored); the remaining inventory is bought at time 20 + T. Cost: 2 * sum v (price - p0) / Q in
half-spreads, with p0 the reference price at time 20. Passes when every episode agrees with the logged cost within
TOL (1e-4 hs), up to a stated share of episodes where a recorded event falls within float rounding of a decision time.

  python x1_validate.py ORIG_WINDOWS.npz LOGGED_RUN.parquet SIM_PARAMS.pt OUT.json [N] [K]
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

TOL = 1e-4


def walk_buy(asks, pref, size, K):
    cash, rem = 0.0, float(size)
    for i in range(K):
        if rem <= 1e-9:
            break
        cur = float(asks[i])
        if cur <= 0:
            continue
        c = min(rem, cur)
        cash += c * (pref + i + 0.5)
        rem -= c
    if rem > 1e-9:
        cash += rem * (pref + K + 0.5)
    return cash


def main(win_path, run_path, params_path, out_path, N=10, K=3):
    z = np.load(win_path)
    t, q, p, st, en, q0 = z["t"], z["q"], z["p"], z["start"], z["end"], z["q0"]
    d = pd.read_parquet(run_path)
    P = torch.load(params_path, map_location="cpu", weights_only=False)
    tab = P["tables"]
    names = list(tab.names)
    vd = tab.vd_units.cpu().numpy().astype(np.float64)
    B = len(d)
    assert B == len(st), (B, len(st))
    mine = np.zeros(B)
    for b in range(B):
        ti = t[st[b]:en[b]]
        a = names.index(d["asset"].iat[b])
        Q = max(float(np.float32(d["q_frac"].iat[b]) * np.float32(vd[a])), 1.0)
        T32 = np.float32(d["T"].iat[b])
        child = np.asarray(d["child"].iat[b], np.float64) * Q

        def state(tt):
            n = int(np.searchsorted(ti, tt, side="right"))
            if n == 0:
                return q0[b, K:2 * K].astype(np.float64), 0.0
            r = st[b] + n - 1
            return q[r, K:2 * K].astype(np.float64), float(p[r])

        _, p0 = state(np.float32(20.0))
        cash, bought = 0.0, 0.0
        for k in range(N):
            tk = np.float32(20.0) + np.float32(np.float32(k) * T32) / np.float32(N) if k else np.float32(20.0)
            asks, pr = state(tk)
            cash += walk_buy(asks, pr, child[k], K)
            bought += child[k]
        rem = Q - bought
        if rem > 1e-9:
            asks, pr = state(np.float32(20.0) + np.float32(np.float32(N) * T32) / np.float32(N))
            cash += walk_buy(asks, pr, rem, K)
        mine[b] = 2.0 * (cash - Q * p0) / Q
    diff = np.abs(mine - d["is_hs"].values.astype(np.float64))
    ok = diff <= TOL
    res = {"episodes": int(B), "agree_within_tol": int(ok.sum()), "share_agree": float(ok.mean()),
           "max_abs_diff_hs": float(diff.max()), "median_abs_diff_hs": float(np.median(diff)),
           "mean_cost_independent_hs": float(mine.mean()), "mean_cost_logged_hs": float(d["is_hs"].mean()),
           "pass": bool(ok.mean() >= 0.999)}
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], *(int(x) for x in a[4:]))
