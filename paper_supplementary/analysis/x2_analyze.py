"""X2 analysis (PLAN_X2.md): placement variants (Part 1) and retrained arms (Part 2) on the X1 cells.

  python x2_analyze.py [R]   -> out/X2_results.json

Per cell and rule: mean and CVaR95 (is_hs) with the two-way bootstrap (days; seeds for the arms), frontier regret D
against the 12-point AC market-order frontier of the same cell and book (X1; market-order schedules never rest an
order, so the trade-through cells share the registered frontier: checked on TWAP), the share of the order left to
the forced final order, and the paired contrasts Q1 (KEEP vs re-post), Q2 (CAP vs MO), Q4 (arm27 vs arm21).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402
from analyze import d_dist  # noqa: E402

A = S.A13
X1, X2 = S.OUT / "X1", S.OUT / "X2"
WD = A / "roots" / "fresh" / "results" / "replay_windows"
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
AC = [f"ac:{k:g}" for k in GRID]
P1 = {"TWAP MO": "run:twap@qrr_s0", "TWAP L1 re-post": "run:twap_l1@qrr_s0", "TWAP CAP": "x:twap:cap",
      "TWAP L1 KEEP": "x:twap:l1_keep", "TWAP L1 KEEP+CAP": "x:twap:l1_keep_cap",
      "AC2 MO": "ac:2", "AC-LO re-post (study)": "run:ac_lo@qrr_s0", "AC2 CAP": "x:ac2:cap",
      "AC2 L1 KEEP": "x:ac2:l1_keep", "AC2 L1 KEEP+CAP": "x:ac2:l1_keep_cap"}
ARMS = {"arm27 (new actions)": [f"x2run:stack@qr_a27_s{s}" for s in range(5)],
        "arm21 (study actions)": [f"x2run:stack@qr_a21_s{s}" for s in range(5)]}
# cell-rule -> (X2 dir, X1 frontier dir, windows file)
CR = {"rp_fresh|registered": ("rp_fresh", "", "rp_fresh", "", "rp_fresh_4096"),
      "rp_fresh_buy|registered": ("rp_fresh_buy", "", "rp_fresh_buy", "", "rp_fresh_buy_4096"),
      "rp_fresh|tt": ("rp_fresh_tt", "", "rp_fresh", "", "rp_fresh_4096"),
      "rp_fresh_buy|tt": ("rp_fresh_buy_tt", "", "rp_fresh_buy", "", "rp_fresh_buy_4096"),
      "rp_fresh|deep": ("rp_fresh", "h0", "rp_fresh", "h0", "rp_fresh_4096"),
      "rp_fresh_buy|deep": ("rp_fresh_buy", "h0", "rp_fresh_buy", "h0", "rp_fresh_buy_4096"),
      "rp_fresh_long|registered": ("rp_fresh_long", "", "rp_fresh_long", "", "rp_fresh_long_2048"),
      "rp_fresh_long_buy|registered": ("rp_fresh_long_buy", "", "rp_fresh_long_buy", "", "rp_fresh_long_buy_2048")}
rng = np.random.default_rng(20261129)


def fmt(x):
    return float(np.round(x, 4))


def summ(a):
    return {"est": fmt(a[0]), "ci95": [fmt(x) for x in S.interval(a[1:])], "p_one_sided_less": fmt((a[1:] >= 0).mean())}


def holm(ps):
    o = sorted(ps, key=lambda k: ps[k])
    adj, run = {}, 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(o) - i) * ps[k]))
        adj[k] = fmt(run)
    return adj


class CellRule:
    def __init__(self, key, R):
        d2, s2, d1, s1, win = CR[key]
        self.d2 = X2 / d2 / s2
        self.d1 = X1 / d1 / s1
        meta = np.load(WD / f"{win}.npz")["meta"]
        _, self.day = np.unique(meta[:, 0].astype(int), return_inverse=True)
        nd = self.day.max() + 1
        self.W = np.vstack([np.ones(nd), np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd)
                                                   for _ in range(R)])])
        self.R, self.c = R, {}

    def path(self, n):
        p = self.d2 / f"{n}.parquet"
        return p if p.exists() else self.d1 / f"{n}.parquet"

    def has(self, n):
        return self.path(n).exists()

    def stats(self, n):
        if n not in self.c:
            d = pd.read_parquet(self.path(n), columns=["is_hs", "hold"] if self._has_hold(n) else ["is_hs"])
            x = d["is_hs"].to_numpy(np.float64)
            m, cv = S.wstats(x, self.W[:, self.day])
            forced = float(np.mean([h[-1] for h in d["hold"]])) if "hold" in d else None
            self.c[n] = {"mean": m, "cvar": cv, "forced": forced}
        return self.c[n]

    def _has_hold(self, n):
        import pyarrow.parquet as pq
        return "hold" in pq.read_schema(self.path(n)).names

    def group(self, names):
        per = {r: self.stats(r) for r in names}
        if len(names) == 1:
            return per[names[0]]
        out = {k: S.seed_combine({r: per[r][k] for r in names}, {"m": names}, self.R, rng)["m"] for k in ("mean", "cvar")}
        f = [per[r]["forced"] for r in names if per[r]["forced"] is not None]
        out["forced"] = float(np.mean(f)) if f else None
        return out

    def diff(self, a, b, k):
        if len(b) == 1 and len(a) > 1:
            b = b * len(a)
        per = {x: self.stats(x)[k] - self.stats(y)[k] for x, y in zip(a, b)}
        return S.seed_combine(per, {"m": list(per)}, self.R, rng)["m"] if len(per) > 1 else list(per.values())[0]


def main(R=10000):
    res = {"plan": "PLAN_X2.md", "R": R}
    chk = {}
    q3p = {}
    for key in CR:
        C = CellRule(key, R)
        if not all(C.has(n) for n in AC):
            res[key] = {"missing_frontier": [n for n in AC if not C.has(n)]}
            continue
        sched = {n: (C.stats(n)["mean"], C.stats(n)["cvar"]) for n in AC}
        out = {"ac_frontier": {n: {"mean": fmt(v[0][0]), "cvar": fmt(v[1][0])} for n, v in sched.items()},
               "methods": {}}
        groups = {**{k: [v] for k, v in P1.items()}, **ARMS}
        for lab, names in groups.items():
            if not all(C.has(n) for n in names):
                out["methods"][lab] = "missing"
                continue
            s = C.group(names)
            D, reach = d_dist(s["mean"], s["cvar"], sched)
            out["methods"][lab] = {"mean": fmt(s["mean"][0]), "cvar": fmt(s["cvar"][0]), "D": summ(D),
                                   "D_reachable": bool(reach[0]),
                                   "forced_final_share": None if s["forced"] is None else fmt(s["forced"])}
            if lab not in ("TWAP MO", "AC2 MO") and not lab.startswith("arm"):
                q3p[f"{key}|{lab}"] = summ(D)["p_one_sided_less"]
        con = {}
        pairs = {"Q1 TWAP KEEP - re-post": ("x:twap:l1_keep", "run:twap_l1@qrr_s0"),
                 "Q1 AC2 KEEP - AC-LO re-post": ("x:ac2:l1_keep", "run:ac_lo@qrr_s0"),
                 "Q2 TWAP CAP - MO": ("x:twap:cap", "run:twap@qrr_s0"), "Q2 AC2 CAP - MO": ("x:ac2:cap", "ac:2"),
                 "TWAP KEEP+CAP - MO": ("x:twap:l1_keep_cap", "run:twap@qrr_s0")}
        for lab, (a, b) in pairs.items():
            if C.has(a) and C.has(b):
                con[lab] = {"mean": summ(C.diff([a], [b], "mean")), "cvar": summ(C.diff([a], [b], "cvar"))}
        if all(C.has(n) for v in ARMS.values() for n in v):
            a27, a21 = ARMS["arm27 (new actions)"], ARMS["arm21 (study actions)"]
            con["Q4 arm27 - arm21"] = {"mean": summ(C.diff(a27, a21, "mean")), "cvar": summ(C.diff(a27, a21, "cvar"))}
            acts = {}
            for n in a27 + a21:
                p = C.d2 / f"actions_{n}.json"
                if p.exists():
                    acts[n] = json.load(open(p))
            if acts:
                tot = {}
                for arm, names in ARMS.items():
                    agg = {}
                    for n in names:
                        for k, v in acts.get(n, {}).items():
                            agg[k] = agg.get(k, 0) + v
                    s = sum(agg.values())
                    tot[arm] = {k: fmt(v / s) for k, v in agg.items()} if s else None
                con["Q4 action shares"] = tot
        out["contrasts"] = con
        # TWAP MO here vs X1 TWAP (registered windows): identical when the X2 environment and fill rule do not matter
        p2, p1 = C.d2 / "run:twap@qrr_s0.parquet", C.d1 / "run:twap@qrr_s0.parquet"
        if p2.exists() and p1.exists():
            chk[key] = fmt(np.abs(pd.read_parquet(p2).is_hs.values - pd.read_parquet(p1).is_hs.values).max())
        res[key] = out
        print(key, {k: (v["mean"], v["cvar"], v["D"]["est"]) for k, v in out["methods"].items() if isinstance(v, dict)},
              flush=True)
    res["check_twap_X2_vs_X1_max_abs_diff_hs"] = chk
    if q3p:
        adj = holm(q3p)
        res["Q3_below_frontier_holm"] = {k: v for k, v in adj.items() if v < 0.05}
        res["Q3_n_tests"] = len(q3p)
    (S.OUT / "X2_results.json").write_text(json.dumps(res, indent=1))
    print("written", S.OUT / "X2_results.json", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
