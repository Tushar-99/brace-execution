"""v4 (PLAN_V4_overlay.md): tests T18-T20 (seed 20261219, Holm over the three) and the level tables.

  python ptests.py t18   -> out/T18T20.json, out/V4/levels_v4.csv, out/V4/training_curves.csv, out/V4/selection.csv
Per-run CVaR95 averaged over the ten seeds; day-clustered paired bootstrap over trading days (10,000 resamples);
one-sided p = share of resamples with overlay CVaR95 - base CVaR95 >= 0. Every comparison uses episodes evaluated in the
same job (checked: same stock, horizon and size per row, kappa = the set's k_ref).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brace.replay.pairing import same_draws

SEED = 20261219
XA = [f"trun:ov_mmm_snes_s{i}" for i in range(10)]
XB = [f"trun:ov_twap_snes_s{i}" for i in range(10)]
MMM, TWAP = "mmm:3", "run:twap@qrr_s0"


def report(v3: Path):
    from ptests import boot, cvar95, holm
    out = v3 / "out"
    fresh_root, u25_root = v3 / "roots/fresh_v3", v3 / "roots/u25_v3"

    def days_of(root, name):
        with np.load(root / "results/replay_windows" / f"{name}_4096.npz") as z:
            d = z["meta"][:, 0].astype(int)
        assert len(d) == 4096
        return d

    def kref(root):
        return json.loads((root / "results/prior/kappa_range.json").read_text())["k_ref"]

    def frames(directory, names, ref_name, k):
        ref = pd.read_parquet(directory / f"{ref_name}.parquet")
        res = {}
        for n in [ref_name] + names:
            f = pd.read_parquet(directory / f"{n}.parquet")
            if (not same_draws(f, ref) or not f.policy.eq(n).all() or not np.isfinite(f.is_hs).all()
                    or not np.allclose(f.kappa, k, atol=1e-5, rtol=0)):
                raise ValueError(f"missing, invalid or unpaired episodes: {directory}/{n}")
            res[n] = f.is_hs.to_numpy(dtype=np.float64)
        return res

    # condition -> (directory, overlay runs, base, root for days / k_ref, window file name, test id or None)
    conds = {
        "fresh_sell_registered": (out / "V4/rp_fresh", XA, MMM, fresh_root, "rp_fresh", "T18"),
        "u25_sell_registered": (out / "V4/rp_u25", XA, MMM, u25_root, "rp_u25", "T19"),
        "fresh_buy_registered": (out / "V4/rp_fresh_buy", XA, MMM, fresh_root, "rp_fresh_buy", None),
        "u25_buy_registered": (out / "V4/rp_u25_buy", XA, MMM, u25_root, "rp_u25_buy", None),
        "fresh_deep_h0_xa": (out / "V4D_xa/rp_fresh/h0", XA, MMM, fresh_root, "rp_fresh", None),
        "fresh_deep_h0": (out / "V4D/rp_fresh/h0", XB, TWAP, fresh_root, "rp_fresh", "T20"),
        "fresh_deep_h10": (out / "V4D/rp_fresh/h10", XB, TWAP, fresh_root, "rp_fresh", None),
        "fresh_deep_h60": (out / "V4D/rp_fresh/h60", XB, TWAP, fresh_root, "rp_fresh", None),
        "fresh_deep_hinf": (out / "V4D/rp_fresh/hinf", XB, TWAP, fresh_root, "rp_fresh", None),
    }
    tests, rows = {}, []
    from brace.stats.cluster_bootstrap import day_bootstrap
    for cname, (d, over, base, root, wname, test) in conds.items():
        if not d.exists():
            print(f"(missing condition {cname}: {d})", flush=True)
            continue
        day = days_of(root, wname)
        F = frames(d, over, base, kref(root))
        X, Y = np.stack([F[n] for n in over]), F[base][None]
        for lab, Z in (("overlay", X), ("base", Y)):
            means, tails = day_bootstrap(Z, day, 20261202, device="cpu")
            rows.append({"condition": cname, "row": lab, "policy": f"{base} + SNES" if lab == "overlay" else base,
                         "runs": len(Z), "orders": Z.shape[1], "days": len(np.unique(day)),
                         "mean_hs": float(Z.mean()), "mean_lo": float(np.percentile(means.mean(1), 2.5)),
                         "mean_hi": float(np.percentile(means.mean(1), 97.5)), "cvar95_hs": float(cvar95(Z).mean()),
                         "cvar_lo": float(np.percentile(tails.mean(1), 2.5)),
                         "cvar_hi": float(np.percentile(tails.mean(1), 97.5)),
                         "cvar95_per_run": json.dumps([round(float(c), 4) for c in cvar95(Z)])})
        if test:
            r = boot(X, Y, day, SEED)
            r.update(condition=cname, overlay=f"{base} + SNES (10 seeds)", comparator=base)
            tests[test] = r
    if set(tests) != {"T18", "T19", "T20"}:
        raise SystemExit(f"tests incomplete: {sorted(tests)}")
    holm(tests)

    sel, curves = [], []
    for arm, root, rid in (("X-A", v3 / "roots/cpu_main", "ov_mmm_snes"), ("X-B", v3 / "roots/w1c", "ov_twap_snes")):
        for s in range(10):
            h = json.loads((root / "results/runs/train_hist" / f"{rid}_s{s}.json").read_text())
            ch = h["chosen_episodes"]
            sel.append({"arm": arm, "seed": s, "chosen_episodes": ch, "kept_base": ch == 0,
                        **{f"val_fitness_{k}": v["fitness"] for k, v in h["selection"].items()},
                        **{f"val_cvar_{k}": v.get("cvar_hs") for k, v in h["selection"].items()}})
            for r in h["history"]:
                curves.append({"arm": arm, "seed": s, "episodes": r.get("episodes"), "mean_hs": r.get("mean_hs"),
                               "cvar_hs": r.get("cvar_hs"), "fit_mean": r.get("fit_mean"),
                               "fit_best": r.get("fit_best"), "theta_norm": r.get("theta_norm")})
    sel = pd.DataFrame(sel)
    summary = {"plan": "PLAN_V4_overlay.md", "test_seed": SEED, "resamples": 10000, "holm_family": ["T18", "T19", "T20"],
               "tests": tests,
               "kept_base_seeds": {a: int(g.kept_base.sum()) for a, g in sel.groupby("arm")},
               "levels": rows}
    (out / "V4").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "V4/levels_v4.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "V4/training_curves.csv", index=False)
    sel.to_csv(out / "V4/selection.csv", index=False)
    (out / "T18T20.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    print(json.dumps(tests, indent=1), flush=True)
