"""v5 (PLAN_V5_nasdaq.md): gates G1-G3, tests N1-N3 on Nasdaq (seed 20261223, Holm over three) and the descriptive
settings (flat, h60, buy) -> out/V5_results.json. The statistics are those of S1-S3 and P1-P6 (v4d_report.analyse, which
computes D with all 15 schedules, CVaR95 against TWAP and against the clones, as v4c_report)."""
import json
import sys

import numpy as np
import pandas as pd

import v4d_report as R4
from brace.replay.pairing import same_draws
from ptests import holm
from v4b_report import NAMES, V3

NQ = ("rp_nq", "rp_nqb", "rp_nqc")
TICKERS = ["AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "GOOG", "INTC", "FB", "MSFT", "NFLX", "NVDA", "PEP", "PYPL",
           "QCOM", "TSLA"]
ROOT, OUT = V3 / "roots/nq_v5", V3 / "out/V5"
R4.SEED = 20261223


def load_raw(setting, draw):
    d = OUT / setting / draw
    kref = json.loads((ROOT / "results/prior/kappa_range.json").read_text())["k_ref"]
    with np.load(ROOT / "results/replay_windows" / f"{draw}_4096.npz") as z:
        day = z["meta"][:, 0].astype(int)
    ref, X = None, []
    for n in NAMES:
        f = pd.read_parquet(d / f"{n}.parquet", columns=["is_hs", "asset", "T", "q_frac", "kappa", "policy", "eval_set",
                                                         "setting"])
        ref = f if ref is None else ref
        assert same_draws(f, ref) and f.policy.eq(n).all() and f.eval_set.eq(draw).all() and f.setting.eq(setting).all()
        assert np.isfinite(f.is_hs).all() and len(f) == len(day) == 4096 and np.allclose(f.kappa, kref, atol=1e-5, rtol=0)
        X.append(f.is_hs.to_numpy(dtype=np.float64))
    if setting != "a14":                                  # same orders as the tested setting (buy: mirrored books)
        s = pd.read_parquet(OUT / "a14" / draw / f"{NAMES[0]}.parquet", columns=["asset", "T", "q_frac", "kappa"])
        assert same_draws(ref, s), f"{setting}: orders differ from the tested setting"
    return np.stack(X), day


R4.load_raw = load_raw


def counts(setting, draws):
    out = {}
    for g, names in (("TWAP", [NAMES[0]]), ("TWAP + SNES", NAMES[1:11])):
        o = b = n = 0
        for s in draws:
            for nm in names:
                c = json.loads((OUT / setting / s / f"{nm}.counts.json").read_text())
                n, o, b = n + c["orders"], o + c["beyond_visible"], b + c["beyond_record"]
        out[g] = {"market_orders": n, "beyond_visible_share": o / max(n, 1), "beyond_record_share": b / max(n, 1)}
    return out


if __name__ == "__main__":
    deep = V3 / "roots/nq_deep"
    gates = {"G1": {t: json.loads((deep / f"deep_{t}.json").read_text()) for t in TICKERS},
             "G2": {s: json.loads((deep / f"deepwin_{s}_4096.json").read_text()) for s in NQ},
             "G3": json.loads((V3 / "out/V5_G3/gate_G3.json").read_text())}
    gates["pass"] = bool(all(v["pass"] for v in gates["G1"].values()) and all(v["pass"] for v in gates["G2"].values())
                         and gates["G3"]["pass"])
    res = {"plan": "PLAN_V5_nasdaq.md", "seed": R4.SEED, "resamples": R4.R, "gates": gates}
    if not gates["pass"]:
        (V3 / "out/V5_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
        sys.exit("gate failed: no tests computed")
    with np.load(ROOT / "results/replay_windows/rp_nq_4096.npz") as z:
        res["days"] = int(len(np.unique(z["meta"][:, 0])))
    res["settings"] = {}
    for st in ("a14", "flat", "h60", "buy"):
        if st != "a14" and not all((OUT / st / s / f"{NAMES[-1]}.parquet").exists() for s in NQ):
            print(f"{st}: not complete, skipped", flush=True)
            continue
        r = {"nq": R4.analyse(st, NQ)}
        r["nq"]["beyond_counts"] = counts(st, NQ)
        r["per_draw"] = {s: R4.analyse(st, (s,)) for s in NQ}
        if st == "buy":
            r["G_mirror"] = {s: json.loads((deep / f"deepwin_{s}_mbuy_4096.json").read_text()) for s in NQ}
        res["settings"][st] = r
        print(st, json.dumps({"D": r["nq"]["frontier"]["over"]["D"], "twap": r["nq"]["vs"]["twap"]}), flush=True)
    u = res["settings"]["a14"]["nq"]
    tests = {"N1": dict(u["frontier"]["over"], claim="frontier regret D < 0 (15 schedules)"),
             "N2": dict(u["vs"]["twap"], claim="CVaR95 below TWAP"),
             "N3": dict(u["vs"]["clone"], claim="CVaR95 below the speed-matched clones")}
    holm(tests)
    res["tests"] = tests
    (V3 / "out/V5_results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(tests, indent=1))
