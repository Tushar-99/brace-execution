"""X1 analysis (PLAN_X1.md): every cell, every method; questions Q1-Q6; reproducibility gate.

  python x1_analyze.py [R]       -> out/X1_results.json, out/X1_vwap/*.npy (cached interval VWAPs)

Statistics: calendar days of the episodes resampled (multinomial, replicate 0 = the sample), seeds resampled within
method (a13stats.seed_combine); mean and CVaR95 (a13stats.wstats); frontier regret D against the 12-point AC
market-order frontier of the same replicate (analyze.d_dist). One-sided p = share of replicates >= 0.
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
X = S.OUT / (sys.argv[2] if len(sys.argv) > 2 else "X1")
TD = A / "tasks" / "x1"
WD = {"fresh": A / "roots" / "fresh" / "results" / "replay_windows", "ext": A / "roots" / "ext" / "results" / "replay_windows"}
GRID = [0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
AC = [f"ac:{k:g}" for k in GRID]
REFS = {"TWAP": "run:twap@qrr_s0", "VWAP-schedule": "run:vwap@qrr_s0", "POV": "run:pov@qrr_s0",
        "KL-robust AC": "run:a9_kl@qrr_s0", "Cartea-Jaimungal": "run:cj@qrr_s0", "AC (calibrated)": "run:ac_cal@qrr_s0"}
LEARN = {"plain BRACE": "stack@qr", "BRACE (adversary)": "brace@qrr", "BRACE + SNES": "ppo_snes@qr",
         "Double DQN placement": "ddqn_place@qr", "posterior ensemble": "a3@qrr", "twin (no adversary)": "stack@qrr"}
CELLS = ["rp_fresh", "rp_fresh_buy", "rp_fresh_large", "rp_fresh_buy_large", "rp_fresh_long", "rp_fresh_long_buy",
         "rp_fresh_long_large", "rp_fresh_long_buy_large", "rp_crypto", "rp_crypto_buy"]
DEEP = ["rp_fresh_large", "rp_fresh_buy_large", "rp_fresh_long_large", "rp_fresh_long_buy_large", "rp_crypto",
        "rp_crypto_buy"]
PAIRS = [("rp_fresh", "rp_fresh_buy"), ("rp_fresh_large", "rp_fresh_buy_large"), ("rp_fresh_long", "rp_fresh_long_buy"),
         ("rp_fresh_long_large", "rp_fresh_long_buy_large"), ("rp_crypto", "rp_crypto_buy")]
COLS = ("is_hs", "is_bps", "vwap_hs")
rng = np.random.default_rng(20261128)


def fmt(x):
    return None if x is None else float(np.round(x, 4))


def spec(cell):
    return json.load(open(TD / f"{cell}.json"))


def cell_root(cell):
    return "ext" if cell.startswith("rp_crypto") else "fresh"


def cell_B(cell):
    return 4096 if cell in ("rp_fresh", "rp_fresh_buy", "rp_fresh_large", "rp_fresh_buy_large") else 2048


def win_path(cell):
    s = spec(cell)
    return WD[cell_root(cell)] / f"{s.get('win_name') or s['name']}_{cell_B(cell)}.npz"


def interval_vwap(cell, T):
    """Per-episode market VWAP over (20, 20 + T] relative to the arrival price, in coarse ticks (PLAN_X1.md)."""
    wp = win_path(cell)
    cache = S.OUT / "X1_vwap" / f"{wp.stem}.npy"   # windows only: shared by both kappa trees
    if cache.exists():
        return np.load(cache)
    z = np.load(wp)
    t, j, v, p, st, en = z["t"], z["j"], z["v"], z["p"], z["start"], z["end"]
    out = np.zeros(len(st))
    for b in range(len(st)):
        tb, jb, vb, pb = t[st[b]:en[b]], j[st[b]:en[b]], v[st[b]:en[b]], p[st[b]:en[b]].astype(np.float64)
        pre = np.concatenate([[0.0], pb[:-1]])
        n0 = int(np.searchsorted(tb, np.float32(20.0), side="right"))
        p0 = pb[n0 - 1] if n0 > 0 else 0.0
        m = (tb > np.float32(20.0)) & (tb <= np.float32(20.0) + np.float32(T[b])) & ((jb == 12) | (jb == 13))
        if m.any():
            px = np.where(jb[m] == 12, pre[m] - 0.5, pre[m] + 0.5)
            out[b] = (vb[m] * px).sum() / vb[m].sum() - p0
    cache.parent.mkdir(parents=True, exist_ok=True)
    import os
    tmp = cache.with_name(f".{cache.stem}.{os.getpid()}.npy")       # atomic: parallel parts share the cache
    np.save(tmp, out)
    os.replace(tmp, cache)
    return out


class Cell:
    def __init__(self, cell, rule, R):
        self.cell, self.rule = cell, rule
        self.dir = X / cell / ("h0" if rule == "deep" else "")
        meta = np.load(win_path(cell))["meta"]
        _, self.day = np.unique(meta[:, 0].astype(int), return_inverse=True)
        nd = self.day.max() + 1
        # day weights per window family (a buy cell and its sell cell share them: paired Q5 contrasts)
        import zlib
        rw = np.random.default_rng(20261128 + zlib.crc32(cell.replace("_buy", "").encode()) % 100000)
        self.W = np.vstack([np.ones(nd), np.stack([np.bincount(rw.integers(0, nd, nd), minlength=nd) for _ in range(R)])])
        self.R = R
        self.n_days = int(nd)
        self._vw = None
        self._cache = {}

    def file(self, name):
        return self.dir / f"{name}.parquet"

    def has(self, name):
        return self.file(name).exists()

    def stats(self, name, col):
        key = (name, col)
        if key not in self._cache:
            d = pd.read_parquet(self.file(name), columns=["is_hs", "is_bps", "T"])
            assert len(d) == len(self.day), (self.file(name), len(d))
            if col == "vwap_hs":
                if self._vw is None:
                    self._vw = interval_vwap(self.cell, d["T"].to_numpy())
                x = 2.0 * self._vw + d["is_hs"].to_numpy(np.float64)
            else:
                x = d[col].to_numpy(np.float64)
            m, c = S.wstats(x, self.W[:, self.day])
            self._cache[key] = {"mean": m, "cvar": c}
        return self._cache[key]

    def method(self, runs, col):
        per = {r: self.stats(r, col) for r in runs}
        return {k: S.seed_combine({r: per[r][k] for r in runs}, {"m": runs}, self.R, rng)["m"] for k in ("mean", "cvar")}

    def diff(self, runs_a, runs_b, col, k="cvar"):
        """Seed-paired difference a - b (runs listed in matching seed order; b may be a single schedule)."""
        if len(runs_b) == 1:
            runs_b = runs_b * len(runs_a)
        per = {ra: self.stats(ra, col)[k] - self.stats(rb, col)[k] for ra, rb in zip(runs_a, runs_b)}
        return S.seed_combine(per, {"m": list(per)}, self.R, rng)["m"]


def summ(a):
    return {"est": fmt(a[0]), "ci95": [fmt(x) for x in S.interval(a[1:])], "p_one_sided_less": fmt((a[1:] >= 0).mean())}


def holm(ps):
    keys = [k for k, p in ps.items() if p is not None]
    o = sorted(keys, key=lambda k: ps[k])
    adj, run = {}, 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(o) - i) * ps[k]))
        adj[k] = fmt(run)
    return adj


def analyse_cell(C):
    runs = lambda m: [f"run:{m}_s{s}" for s in range(5)]  # noqa: E731
    need = list(REFS.values()) + AC + [r for m in LEARN.values() for r in runs(m)]
    missing = [n for n in need if not C.has(n)]
    res = {"cell": C.cell, "rule": C.rule, "n_days": C.n_days, "episodes": int(len(C.day)), "missing": missing}
    if missing:
        return res
    for col in COLS:
        out = {"methods": {}}
        sched = {n: (C.stats(n, col)["mean"], C.stats(n, col)["cvar"]) for n in AC}
        out["ac_frontier"] = {n: {"mean": fmt(v[0][0]), "cvar": fmt(v[1][0])} for n, v in sched.items()}
        for lab, n in REFS.items():
            s = C.stats(n, col)
            D, reach = d_dist(s["mean"], s["cvar"], sched)
            out["methods"][lab] = {"mean": fmt(s["mean"][0]), "cvar": fmt(s["cvar"][0]), "D": summ(D),
                                   "D_reachable": bool(reach[0])}
        for lab, m in LEARN.items():
            s = C.method(runs(m), col)
            D, reach = d_dist(s["mean"], s["cvar"], sched)
            out["methods"][lab] = {"mean": fmt(s["mean"][0]), "cvar": fmt(s["cvar"][0]), "D": summ(D),
                                   "D_reachable": bool(reach[0]),
                                   "per_seed": {r: {"mean": fmt(C.stats(r, col)["mean"][0]),
                                                    "cvar": fmt(C.stats(r, col)["cvar"][0])} for r in runs(m)}}
        tw = [REFS["TWAP"]]
        out["Q1_plainBRACE_minus_TWAP_cvar"] = summ(C.diff(runs("stack@qr"), tw, col))
        out["Q1_plainBRACE_minus_TWAP_mean"] = summ(C.diff(runs("stack@qr"), tw, col, "mean"))
        cl = [f"cloneG:ppo_snes@qr_s{s}" for s in range(5)]
        if all(C.has(c) for c in cl):
            out["Q2_SNES_minus_cloneG_cvar"] = summ(C.diff(runs("ppo_snes@qr"), cl, col))
            out["Q2_SNES_minus_cloneG_mean"] = summ(C.diff(runs("ppo_snes@qr"), cl, col, "mean"))
        cl2 = [f"cloneG:stack@qr_s{s}" for s in range(5)]
        if all(C.has(c) for c in cl2):
            out["plainBRACE_minus_cloneG_cvar"] = summ(C.diff(runs("stack@qr"), cl2, col))
            out["plainBRACE_minus_cloneG_mean"] = summ(C.diff(runs("stack@qr"), cl2, col, "mean"))
        out["Q4_adversary_minus_twin_cvar"] = summ(C.diff(runs("brace@qrr"), runs("stack@qrr"), col))
        out["Q4_adversary_minus_twin_mean"] = summ(C.diff(runs("brace@qrr"), runs("stack@qrr"), col, "mean"))
        rank = sorted(out["methods"], key=lambda k: out["methods"][k]["mean"])
        out["rank_by_mean"] = rank
        out["rank_by_cvar"] = sorted(out["methods"], key=lambda k: out["methods"][k]["cvar"])
        res[col] = out
    return res


def pair(Cs, Cb, col):
    """Q5: buy minus sell on identical episodes (same days, same bootstrap weights: Cb shares Cs's W)."""
    out = {}
    for lab, n in list(REFS.items()) + [(k, None) for k in LEARN]:
        names = [n] if n else [f"run:{LEARN[lab]}_s{s}" for s in range(5)]
        dm = {r: Cb.stats(r, col)["mean"] - Cs.stats(r, col)["mean"] for r in names}
        dc = {r: Cb.stats(r, col)["cvar"] - Cs.stats(r, col)["cvar"] for r in names}
        out[lab] = {"mean_buy_minus_sell": summ(S.seed_combine(dm, {"m": names}, Cs.R, rng)["m"]),
                    "cvar_buy_minus_sell": summ(S.seed_combine(dc, {"m": names}, Cs.R, rng)["m"])}
    return out


def _cmp(dir_a, refs, pattern="*.parquet"):
    rows = {}
    for p in sorted(dir_a.glob(pattern)):
        for rd in refs:
            q = rd / p.name
            if q.exists():
                a = pd.read_parquet(p, columns=["is_hs"]).is_hs.to_numpy(np.float64)
                b = pd.read_parquet(q, columns=["is_hs"]).is_hs.to_numpy(np.float64)
                rows[p.stem] = fmt(np.abs(a - b).max()) if len(a) == len(b) else "length mismatch"
                break
    ok = all(isinstance(v, float) and v <= 1e-4 for v in rows.values())
    return {"compared": len(rows), "max_abs_diff_hs": rows, "pass": bool(ok and rows)}


def gate():
    """Reproducibility gates (PLAN_X1.md): the rp_fresh sell cell repeats existing evaluations exactly.
    kappa = 6.0 tree (X1_k6) against the original E5 / F15 / F3 runs (also 6.0); kappa = 18.58 tree (X1) against the
    K18 re-runs (out_k18) for policies and against E5 for schedules; schedules must not depend on kappa."""
    O, K = S.OUT, A / "out_k18"
    res = {}
    if (O / "X1_k6" / "rp_fresh").exists():
        res["kappa6_vs_original"] = _cmp(O / "X1_k6" / "rp_fresh", [O / "E5" / "rp_fresh", O / "F15" / "rp_fresh",
                                                                    O / "F3" / "rp_fresh"])
    if (X / "rp_fresh").exists():
        res["kappa18_vs_K18"] = _cmp(X / "rp_fresh", [K / "E5" / "rp_fresh", K / "F15" / "rp_fresh",
                                                      K / "F3" / "rp_fresh"], "run:*.parquet")
        res["kappa18_schedules_vs_E5"] = _cmp(X / "rp_fresh", [O / "E5" / "rp_fresh"], "ac:*.parquet")
        if (O / "X1_k6").exists():
            ind = {}
            for c in CELLS:
                for sub in ("", "h0"):
                    da, db = X / c / sub, O / "X1_k6" / c / sub
                    if da.exists() and db.exists():
                        r = _cmp(da, [db], "ac:*.parquet")
                        r2 = _cmp(da, [db], "run:twap@qrr_s0.parquet")
                        ind[f"{c}/{sub or 'reg'}"] = {"ac_grid": r["pass"], "twap": r2["pass"], "n": r["compared"] + r2["compared"]}
            res["schedules_kappa_independent"] = ind
    return res


def main(R=10000, only=None, part=None):
    """only: list of cells (parallel part, written to out/<tree>_parts/<part>.json); None: all cells and the summary."""
    res = {"plan": "PLAN_X1.md", "R": R}
    if only is None:
        res["gate_reproducibility"] = gate()
        print(json.dumps(res["gate_reproducibility"])[:400], flush=True)
    cells = {}
    for c in CELLS:
        if only is not None and c not in only:
            continue
        for rule in ("registered",) + (("deep",) if c in DEEP else ()):
            if not (X / c / ("h0" if rule == "deep" else "")).exists():
                continue
            C = Cell(c, rule, R)
            cells[(c, rule)] = C
            r = analyse_cell(C)
            res[f"{c}|{rule}"] = r
            if not r["missing"]:
                q = r["is_hs"]
                print(c, rule, "Q1", q["Q1_plainBRACE_minus_TWAP_cvar"], "Q4", q["Q4_adversary_minus_twin_cvar"],
                      "Q2", q.get("Q2_SNES_minus_cloneG_cvar"), flush=True)
            else:
                print(c, rule, "missing", len(r["missing"]), flush=True)
    # Q5 pairs: buy and sell cells share the day weights (same windows, same family seed)
    q5 = {}
    for s, b in PAIRS:
        for rule in ("registered", "deep"):
            if (s, rule) in cells and (b, rule) in cells and not res[f"{s}|{rule}"]["missing"] \
                    and not res[f"{b}|{rule}"]["missing"]:
                Cs, Cb = cells[(s, rule)], cells[(b, rule)]
                assert np.array_equal(Cs.day, Cb.day) and np.array_equal(Cs.W, Cb.W)
                q5[f"{s}|{rule}"] = {col: pair(Cs, Cb, col) for col in ("is_hs", "vwap_hs")}
    res["Q5_buy_minus_sell"] = q5
    if only is not None:
        d = S.OUT / f"{X.name}_parts"
        d.mkdir(exist_ok=True)
        (d / f"{part}.json").write_text(json.dumps(res, indent=1))
        print("written part", d / f"{part}.json", flush=True)
        return
    summarise(res)


def summarise(res):
    # Holm across cells per question (is_hs; registered and deep rules separately)
    for qk in ("Q1_plainBRACE_minus_TWAP_cvar", "Q2_SNES_minus_cloneG_cvar", "Q4_adversary_minus_twin_cvar"):
        for rule in ("registered", "deep"):
            ps = {c: res[f"{c}|{rule}"]["is_hs"][qk]["p_one_sided_less"] for c in CELLS
                  if f"{c}|{rule}" in res and not res[f"{c}|{rule}"]["missing"] and qk in res[f"{c}|{rule}"]["is_hs"]}
            if ps:
                res[f"holm|{qk}|{rule}"] = holm(ps)
    # Q3: learned methods below the frontier (D < 0) after Holm over cells x methods, per rule
    for rule in ("registered", "deep"):
        ps = {}
        for c in CELLS:
            r = res.get(f"{c}|{rule}")
            if r and not r["missing"]:
                for lab in LEARN:
                    ps[f"{c}|{lab}"] = r["is_hs"]["methods"][lab]["D"]["p_one_sided_less"]
        if ps:
            adj = holm(ps)
            res[f"Q3_below_frontier|{rule}"] = {k: v for k, v in adj.items() if v < 0.05}
            res[f"Q3_n_tests|{rule}"] = len(ps)
    (S.OUT / f"{X.name}_results.json").write_text(json.dumps(res, indent=1))
    print("written", S.OUT / f"{X.name}_results.json", flush=True)


def merge():
    d = S.OUT / f"{X.name}_parts"
    res = {"plan": "PLAN_X1.md", "gate_reproducibility": gate(), "Q5_buy_minus_sell": {}, "parts": []}
    for p in sorted(d.glob("*.json")):
        r = json.load(open(p))
        res["R"] = r["R"]
        res["parts"].append(p.name)
        res["Q5_buy_minus_sell"].update(r.pop("Q5_buy_minus_sell"))
        res.update({k: v for k, v in r.items() if "|" in k})
    summarise(res)


if __name__ == "__main__":
    # x1_analyze.py R [tree] [cells,comma,separated PART] | x1_analyze.py merge [tree]
    if sys.argv[1] == "merge":
        merge()
    else:
        main(int(sys.argv[1]), sys.argv[3].split(",") if len(sys.argv) > 3 else None,
             sys.argv[4] if len(sys.argv) > 4 else None)
