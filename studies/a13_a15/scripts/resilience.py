"""A14 F2: data-calibrated resilience of the visible bid depth (PLAN_A14.md).

For every replay set, from that set's own recorded events (its stocks, its split): after each large recorded market
sell (event type M_bid, size in the stock-day's top 10 % of M_bid sizes) that lowers the visible bid depth (sum of the
3 coarse bid queues, AES units), follow the deficit  depth_pre - depth(t + tau)  for tau on a grid, minus the same
quantity at random times of the same stock-days (control). Pooled response R(tau) = sum(deficit(tau) - control) /
sum(deficit(0)); the half-life h* is the tau where R falls to 0.5 (log-linear interpolation; 600 s if never).
Secondary: the same with every depth-lowering M_bid event.

  BRACE_ROOT=<study root> PYTHONPATH=<code>/src:. python resilience.py SET [SET ...]   -> out/F2/resilience_<SET>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import harness as H  # noqa: E402
from brace.replay.replay import _read_asset  # noqa: E402

TAUS = np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600], dtype=np.float64)
M_BID = 4 * 3 + 0
rng = np.random.default_rng(20261128)


def asset_sums(a, top_only):
    """Per-tau sums over one stock (all its days): event deficits, their deficit at 0, counts, control sums/counts."""
    t, day, tix, v = a["t"], a["day"], a["tix"], a["v"].astype(np.float64)
    pre = np.clip(a["q_pre"][:, :3], 0, None).sum(1).astype(np.float64)
    post = np.clip(a["q_post"][:, :3], 0, None).sum(1).astype(np.float64)
    K = len(TAUS)
    ST, S0, NT, CT, NC = (np.zeros(K) for _ in range(5))
    n_ev = 0
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        if len(idx) < 100:
            continue
        lo, hi = idx[0], idx[-1] + 1
        td, dpre, dpost = t[lo:hi], pre[lo:hi], post[lo:hi]
        tend = td[-1]
        m = np.flatnonzero(tix[lo:hi] == M_BID)
        if len(m) == 0:
            continue
        if top_only:
            vm = v[lo:hi][m]
            m = m[vm >= np.quantile(vm, 0.9)]
        d0 = dpre[m] - dpost[m]
        keep = d0 > 0
        m, d0 = m[keep], d0[keep]
        if len(m) == 0:
            continue
        te, base = td[m], dpre[m]
        n_ev += len(m)
        u = rng.uniform(td[0], tend, size=5 * len(m))          # control: random times of the same stock-day
        iu = np.searchsorted(td, u, side="right") - 1
        u, du = u[iu >= 0], dpost[iu[iu >= 0]]
        for k, tau in enumerate(TAUS):
            ok = te + tau <= tend
            j = np.searchsorted(td, te[ok] + tau, side="right") - 1
            ST[k] += (base[ok] - dpost[j]).sum()
            S0[k] += d0[ok].sum()
            NT[k] += ok.sum()
            okc = u + tau <= tend
            ju = np.searchsorted(td, u[okc] + tau, side="right") - 1
            CT[k] += (du[okc] - dpost[ju]).sum()
            NC[k] += okc.sum()
    return ST, S0, NT, CT, NC, n_ev


def response(ST, S0, NT, CT, NC):
    ctl = np.where(NC > 0, CT / np.maximum(NC, 1), 0.0)
    return (ST - NT * ctl) / np.maximum(S0, 1e-12), ctl


def half_life(R):
    below = np.flatnonzero(R <= 0.5)
    if len(below) == 0:
        return 600.0, False
    k = below[0]
    if k == 0:
        return float(TAUS[0]), True
    x0, x1 = np.log(TAUS[k - 1]), np.log(TAUS[k])
    y0, y1 = R[k - 1], R[k]
    return float(np.exp(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0))), True


def main(sets):
    cfg = H.load_config()
    S = H.eval_sets(cfg)
    out_dir = H.OUT / "F2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sets:
        spec = S[name]
        res = {"set": name, "market": spec["market"], "split": spec["split"], "assets": spec["assets"], "taus": TAUS.tolist()}
        for top_only, key in ((True, "top10"), (False, "all")):
            tot = [np.zeros(len(TAUS)) for _ in range(5)]
            n_ev, per_asset = 0, {}
            for tk in spec["assets"]:
                try:
                    a = _read_asset(spec["market"], tk, spec["split"], 3)
                except Exception as e:  # noqa: BLE001
                    per_asset[tk] = {"error": str(e)[:200]}
                    continue
                *sums, ne = asset_sums(a, top_only)
                del a
                Ra, _ = response(*sums)
                per_asset[tk] = {"events": int(ne), "half_life_s": half_life(Ra)[0], "R": np.round(Ra, 4).tolist()}
                tot = [x + y for x, y in zip(tot, sums)]
                n_ev += ne
                print(f"{name} {key} {tk}: {ne} events, h={per_asset[tk]['half_life_s']:.2f} s", flush=True)
            R, ctl = response(*tot)
            h, reached = half_life(R)
            hs = [v["half_life_s"] for v in per_asset.values() if "half_life_s" in v]
            res[key] = {"events": int(n_ev), "R": np.round(R, 4).tolist(), "control_per_event": np.round(ctl, 4).tolist(),
                        "half_life_s": round(h, 3), "reached_half": reached,
                        "median_asset_half_life_s": float(np.median(hs)) if hs else None, "per_asset": per_asset}
            print(f"{name} {key}: h* = {h:.2f} s over {n_ev} events; R = {np.round(R, 3).tolist()}", flush=True)
        (out_dir / f"resilience_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
