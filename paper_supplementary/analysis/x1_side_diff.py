"""Post hoc buy-vs-sell interaction test (PLAN_X1_SIDE.md, sha add435a0).

  x1_side_diff.py R CELL RULE   -> out/X1_side_parts/CELL_RULE.json   (CELL = the sell cell of a pair)
  x1_side_diff.py merge         -> out/X1_side_results.json           (Holm, two-sided)

Contrast per policy seed on each side, then buy minus sell per seed, then seeds combined (a13stats.seed_combine).
The buy and sell cells share X1's day weights (Cell: family seed from the cell name without "_buy").
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
_argv, sys.argv = sys.argv, sys.argv[:1]          # x1_analyze reads sys.argv[2] at import (tree name)
import x1_analyze as XA  # noqa: E402
sys.argv = _argv
import a13stats as S  # noqa: E402

XA.X = S.OUT / "X1"
PARTS = S.OUT / "X1_side_parts"
PAIRS = dict(XA.PAIRS)
rng = np.random.default_rng(20261129)


def runs(m):
    return [f"run:{m}_s{s}" for s in range(5)]


TWAP = [XA.REFS["TWAP"]]
CONTRASTS = {  # name: (runs a, runs b, statistic, X1 key for the replicate-0 check)
    "I1_plainBRACE_minus_TWAP_cvar": (runs("stack@qr"), TWAP, "cvar", "Q1_plainBRACE_minus_TWAP_cvar"),
    "I2_plainBRACE_minus_TWAP_mean": (runs("stack@qr"), TWAP, "mean", "Q1_plainBRACE_minus_TWAP_mean"),
    "I3_SNES_minus_cloneG_cvar": (runs("ppo_snes@qr"), [f"cloneG:ppo_snes@qr_s{s}" for s in range(5)], "cvar",
                                  "Q2_SNES_minus_cloneG_cvar"),
    "I4_adversary_minus_twin_cvar": (runs("brace@qrr"), runs("stack@qrr"), "cvar", "Q4_adversary_minus_twin_cvar"),
}


def fm(x):
    return float(np.round(x, 4))


def per_seed(C, a, b, k, col):
    b = b * len(a) if len(b) == 1 else b
    return {ra: C.stats(ra, col)[k] - C.stats(rb, col)[k] for ra, rb in zip(a, b)}


def summ2(a):
    lo, hi = S.interval(a[1:])
    ge, le = (a[1:] >= 0).mean(), (a[1:] <= 0).mean()
    return {"est": fm(a[0]), "ci95": [fm(lo), fm(hi)], "p_two_sided": fm(min(1.0, 2 * min(ge, le)))}


def part(R, sell, rule):
    buy = PAIRS[sell]
    Cs, Cb = XA.Cell(sell, rule, R), XA.Cell(buy, rule, R)
    assert np.array_equal(Cs.day, Cb.day) and np.array_equal(Cs.W, Cb.W), "buy/sell day weights differ"
    x1 = json.load(open(S.OUT / "X1_results.json"))
    cols = ("is_bps", "is_hs") if sell.startswith("rp_crypto") else ("is_hs",)
    res = {"plan": "PLAN_X1_SIDE.md", "R": R, "sell": sell, "buy": buy, "rule": rule, "n_days": Cs.n_days,
           "episodes": int(len(Cs.day))}
    for col in cols:
        out = {}
        for name, (a, b, k, xk) in CONTRASTS.items():
            if not all(C.has(n) for C in (Cs, Cb) for n in set(a) | set(b)):
                out[name] = {"not_run": "inputs not computed for this cell and rule (X1 reports no such contrast here)"}
                print(sell, rule, col, name, "not run", flush=True)
                continue
            ds, db = per_seed(Cs, a, b, k, col), per_seed(Cb, a, b, k, col)
            sell_m = S.seed_combine(ds, {"m": list(ds)}, R, rng)["m"]
            buy_m = S.seed_combine(db, {"m": list(db)}, R, rng)["m"]
            inter = S.seed_combine({r: db[r] - ds[r] for r in ds}, {"m": list(ds)}, R, rng)["m"]
            for side, cell, v in (("sell", sell, sell_m), ("buy", buy, buy_m)):   # gate: replicate 0 = X1 estimate
                ref = x1[f"{cell}|{rule}"][col][xk]["est"]
                assert abs(v[0] - ref) < 1e-3, (name, side, col, v[0], ref)
            out[name] = {"sell": fm(sell_m[0]), "buy": fm(buy_m[0]), "buy_minus_sell": summ2(inter)}
            print(sell, rule, col, name, out[name], flush=True)
        res[col] = out
    PARTS.mkdir(exist_ok=True)
    (PARTS / f"{sell}_{rule}.json").write_text(json.dumps(res, indent=1))
    print("written", PARTS / f"{sell}_{rule}.json", flush=True)


def merge():
    res = {"plan": "PLAN_X1_SIDE.md", "status": "post hoc", "pairs": {}}
    for p in sorted(PARTS.glob("*.json")):
        r = json.load(open(p))
        res["R"] = r["R"]
        res["pairs"][f"{r['sell']}|{r['rule']}"] = r
    unit = lambda key: "is_bps" if key.startswith("rp_crypto") else "is_hs"  # noqa: E731  (primary unit per pair)
    for rule in ("registered", "deep"):
        keys = [k for k in res["pairs"] if k.endswith("|" + rule)]
        for name in CONTRASTS:
            ps = {k.split("|")[0]: res["pairs"][k][unit(k)][name]["buy_minus_sell"]["p_two_sided"] for k in keys
                  if "buy_minus_sell" in res["pairs"][k][unit(k)][name]}
            if ps:
                res[f"holm|{name}|{rule}"] = XA.holm(ps)
    n_reg = len([k for k in res["pairs"] if k.endswith("|registered")])
    assert n_reg == 5, f"expected 5 registered pairs, found {n_reg}"
    res["reading_I1_registered"] = ("no difference between the sides detected"
                                    if min(res["holm|I1_plainBRACE_minus_TWAP_cvar|registered"].values()) >= 0.05
                                    else "side difference detected in at least one pair")
    (S.OUT / "X1_side_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("holm", "reading"))}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        part(int(sys.argv[1]), sys.argv[2], sys.argv[3])
