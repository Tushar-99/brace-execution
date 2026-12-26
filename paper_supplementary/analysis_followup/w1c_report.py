"""Complete the registered W1c analyses after all five final replay conditions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from brace.stats.cluster_bootstrap import day_bootstrap
from brace.replay.pairing import same_draws


def report(v3):
    from ptests import cvar95, holm
    out = v3 / "out"
    result_dir = out / "W1c"
    selection = json.loads((result_dir / "selection.json").read_text())
    arm, iteration = selection["arm"], selection["iteration"]
    policies = [f"trun:w1c_{arm}_s{i}_it{iteration}" for i in range(10)]
    comparator = selection["ac_val"]["policy"]
    twap = "run:twap@qrr_s0"
    study = [f"run:stack@qr_s{i}" for i in range(10)]
    h0 = out / "W1/rp_fresh/h0"
    keys = ["asset", "T", "q_frac"]
    expected = pd.read_parquet(h0 / f"{twap}.parquet", columns=keys)
    root = v3 / "roots/fresh_v3"
    with np.load(root / "results/replay_windows/rp_fresh_4096.npz") as archive:
        days = archive["meta"][:, 0].astype(int)
    if len(days) != 4096 or len(np.unique(days)) != 107 or len(expected) != len(days):
        raise ValueError("Fresh-day windows disagree with PLAN_V3_W1c")
    kref = json.loads((root / "results/prior/kappa_range.json").read_text())["k_ref"]
    device = os.environ.get("BRACE_BOOTSTRAP_DEVICE", "cpu")

    def episodes(directory, name, h):
        frame = pd.read_parquet(directory / f"{name}.parquet")
        if (not same_draws(frame, expected) or not frame.eval_set.eq("rp_fresh").all()
                or not frame.policy.eq(name).all() or not np.isfinite(frame.is_hs).all()
                or not np.allclose(frame.kappa, kref, atol=1e-5, rtol=0)):
            raise ValueError(f"Missing, invalid, or unpaired episodes in {directory}/{name}")
        if h != "registered" and not frame.half_life.eq(float(h[1:])).all():
            raise ValueError(f"Incorrect half-life in {directory}/{name}")
        return frame

    levels, depth, inputs = {}, [], {}
    for h in ("h0", "h10", "h60", "hinf", "registered"):
        directory = result_dir / "rp_fresh" if h == "registered" else out / "W1/rp_fresh" / h
        frames = [episodes(directory, name, h) for name in policies]
        X = np.stack([f.is_hs.to_numpy(dtype=np.float64) for f in frames])
        inputs[h] = X
        means, tails = day_bootstrap(X, days, 20261202, device=device)
        levels[h] = {"runs": len(X), "mean": float(X.mean()), "cvar95": float(cvar95(X).mean()),
                     "mean_ci95": np.percentile(means.mean(1), [2.5, 97.5]).tolist(),
                     "cvar95_ci95": np.percentile(tails.mean(1), [2.5, 97.5]).tolist(),
                     "cvar95_per_run": cvar95(X).tolist()}
        if h != "registered":
            for name, frame in zip(policies, frames):
                counts = json.loads((directory / f"counts_{name}.json").read_text())[name]
                if not 0 <= counts["beyond_real"] <= counts["beyond_visible"] <= counts["orders"]:
                    raise ValueError(f"Invalid market-order counts for {name} at {h}")
                depth.append({"half_life": h, "policy": name, **counts, "episodes": len(frame),
                              "episodes_beyond_visible": int(frame.deep_any.sum()),
                              "episodes_beyond_real": int(frame.beyond_real.sum())})

    tests = {}
    X = inputs["h0"]
    # One contrast per distinct comparator, with every registered hypothesis
    # counted for multiplicity even if AC-val coincides with TWAP.
    comparisons = [("T15", "TWAP", [twap]), ("T16", "BRACE (v2, 10 seeds)", study)]
    if comparator != twap:
        comparisons.append(("T17", selection["ac_val"]["label"], [comparator]))
    for test, label, names in comparisons:
        Y = np.stack([episodes(h0, name, "h0").is_hs.to_numpy(dtype=np.float64) for name in names])
        _, samples = day_bootstrap(np.vstack([X, Y]), days, 20261207, device=device)
        delta = samples[:, :len(X)].mean(1) - samples[:, len(X):].mean(1)
        left, right = float(cvar95(X).mean()), float(cvar95(Y).mean())
        tests[test] = {"comparator": label, "policy_cvar": left, "comparator_cvar": right,
                       "policy_mean": float(X.mean()), "comparator_mean": float(Y.mean()), "diff": left - right,
                       "ci95": np.percentile(delta, [2.5, 97.5]).tolist(), "p_one_sided": float((delta >= 0).mean()),
                       "days": len(np.unique(days)), "orders": len(days)}
    if comparator == twap:
        tests["T17"] = dict(tests["T15"])
    holm(tests)
    if comparator == twap:
        tests["T17"] = {"same_as": "T15", "note": "AC-val is TWAP; included in the Holm family and reported once."}

    curves = []
    for method in ("ft", "pr"):
        for seed in range(10):
            path = v3 / "roots/w1c/results/runs/train_hist" / f"w1c_{method}_s{seed}.json"
            hist = json.loads(path.read_text())["history"]
            if [r["it"] for r in hist] != list(range(200)):
                raise ValueError(f"Incomplete optimizer history in {path}")
            curves.extend({"arm": method, "seed": seed, "iteration": r["it"]+1,
                           "mean_hs": r["mean_hs"], "cvar95_hs": r["cvar_hs"]} for r in hist)
    summary = {"selection": selection, "policies": policies, "tests": tests, "w1c_levels_by_half_life": levels,
               "resamples": 10000, "test_seed": 20261207, "holm_family_size": 3}
    # Keep the registered comparison table's original policy groups and interval
    # definitions. W1c supplies the one additional row evaluated on these episodes.
    table = pd.read_csv(out / "levels_W1_h0.csv")
    label = "W1c BRACE (trained on the deep book)"
    orig = table.loc[table.policy != label]
    entry = levels["h0"]
    row = dict(policy=label, runs=10, orders=len(days), days=len(np.unique(days)), mean_hs=entry["mean"],
               mean_lo=entry["mean_ci95"][0], mean_hi=entry["mean_ci95"][1], cvar95_hs=entry["cvar95"],
               cvar_lo=entry["cvar95_ci95"][0], cvar_hi=entry["cvar95_ci95"][1])
    with TemporaryDirectory(dir=result_dir) as tmp:
        stage = Path(tmp)
        pd.concat([orig, pd.DataFrame([row])], ignore_index=True).to_csv(stage / "deep_comparison.csv", index=False)
        pd.DataFrame(curves).to_csv(stage / "training_curves.csv", index=False)
        pd.DataFrame(depth).to_csv(stage / "depth_counts.csv", index=False)
        (stage / "T15T17.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name in ("deep_comparison.csv", "training_curves.csv", "depth_counts.csv"):
            os.replace(stage / name, result_dir / name)
        os.replace(stage / "T15T17.json", out / "T15T17.json")
    print(json.dumps(tests, indent=2), flush=True)
