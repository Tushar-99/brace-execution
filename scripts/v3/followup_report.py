"""Verify paired execution, training and data splits, then publish descriptive results."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from brace.replay.pairing import same_draws


def tail(x):
    x = np.asarray(x, dtype=np.float64)
    k = int(np.ceil(len(x) * 0.05))
    return float(np.partition(x, len(x) - k)[-k:].mean())


def metrics(frame, scenario):
    residual = frame.remaining_fraction.to_numpy()
    if (not np.isfinite(frame.select_dtypes("number")).all().all() or
            (residual < -1e-5).any() or (residual > 1 + 1e-5).any() or frame.max_inventory_error.max() > 1e-4):
        raise ValueError("Nonfinite data, overfill or inventory reconciliation error")
    completed = np.abs(residual) <= 1e-5
    row = {"parents": len(frame), "completed": int(completed.sum()), "mean_remaining_fraction": residual.mean(),
           "max_inventory_error": frame.max_inventory_error.max(), **frame[["halt", "stale", "size", "accepted"]].sum().to_dict()}
    if scenario == "calibrated":
        if not completed.all():
            raise ValueError("An unguarded order failed to complete")
        costs = frame.is_hs.to_numpy(dtype=float)
        k = int(np.ceil(len(frame) * .05))
        worst = np.argsort(costs, kind="stable")[-k:]
        row.update(mean_hs=float(costs.mean()), cvar95_hs=tail(costs),
                   beyond_ten_fraction=frame.beyond_ten.mean(),
                   beyond_ten_in_worst_fraction=frame.beyond_ten.iloc[worst].mean())
    return row


def collect(v, out, later):
    selected = json.loads((v / "out/W1c/selection.json").read_text())
    twap = selected["ac_val"]["policy"]
    w1c = [f"trun:w1c_{selected['arm']}_s{i}_it{selected['iteration']}" for i in range(10)]
    names = [twap, *w1c]
    root = v / "roots/fresh_v3/results/replay_windows"
    with np.load(root / "rp_fresh_4096.npz") as z:
        days = z["meta"][:, 0].astype(int)
    ref = pd.read_parquet(v / "out/W1/rp_fresh/h0" / f"{twap}.parquet")
    rows = []
    for scenario in ("calibrated", "limits", "halt", "paced"):
        for name in names:
            x = pd.read_parquet(out / "execution" / scenario / f"{name}.parquet")
            if (len(x) != 4096 or not same_draws(x, ref) or not np.array_equal(x.q_frac, ref.q_frac)
                    or not np.array_equal(x.day, days)):
                raise ValueError(f"Mismatched episodes for {scenario}/{name}")
            rows.append({"scenario": scenario, "policy": name, **metrics(x, scenario)})
    horizons = []
    for h in (30, 60):
        setname = f"rp_fresh_h{h}"
        base = v / "out/W5" / setname
        new = out / "horizons" / setname
        ref = pd.read_parquet(base / f"{twap}.parquet")
        rerun = pd.read_parquet(new / f"{twap}.parquet")
        max_diff = float(np.max(np.abs(rerun.is_hs - ref.is_hs)))
        if max_diff > 0.0001 or not same_draws(rerun, ref):
            raise ValueError(f"TWAP replication failed at {h} minutes: {max_diff}")
        for policy, p in [(twap, new), ("ac:6", base), ("mmm:3", base)] + [
                (f"{kind}_s{i}", folder) for i in range(3)
                for kind, folder in (("trun:stack@qr_longpilot", new), ("run:stack@qr", base))]:
            x = pd.read_parquet(p / f"{policy}.parquet")
            if (len(x) != 1024 or not same_draws(x, ref) or not np.isfinite(x.is_hs).all()
                    or not x["T"].eq(h * 60).all() or not x.kappa.eq(ref.kappa).all()):
                raise ValueError(f"Mismatched W5 test for {policy}")
            horizons.append(dict(minutes=h, policy=policy, mean_hs=float(x.is_hs.to_numpy(dtype=float).mean()),
                                 cvar95_hs=tail(x.is_hs), twap_replication_error=max_diff))
    for i in range(3):
        history = json.loads(next((out / f"horizons/seed{i}/results/runs/train_hist").glob("*.json")).read_text())["history"]
        if [r["it"] for r in history] != list(range(5)):
            raise ValueError("Missing PPO updates")
    tables = {"execution": pd.DataFrame(rows), "horizons": pd.DataFrame(horizons)}
    if later:
        from later_days import ASSETS, DAYS, HORIZONS, TIMES
        frames = []
        for day in DAYS:
            x = pd.read_parquet(out / "later_days" / f"{day}.parquet")
            if (len(x) != 64 * 33 or set(x.policy) != set(names) or set(x.scenario) != {"calibrated", "limits", "paced"}
                    or not x.day.eq(int(day.replace("-", ""))).all()):
                raise ValueError(f"Incomplete later-day test for {day}")
            frames.append(x)
        history = pd.concat(frames, ignore_index=True)
        rows = []
        for (scenario, name), x in history.groupby(["scenario", "policy"]):
            if (len(x) != 448 or x.duplicated(["day", "asset", "start_second"]).any()
                    or set(x.asset) != set(ASSETS) or set(x.start_second) != set(TIMES)
                    or not x.q_frac.eq(np.float32(0.001)).all()
                    or not np.array_equal(x["T"], x.start_second.map(dict(zip(TIMES, HORIZONS))))):
                raise ValueError(f"Mismatched later-day orders for {scenario}/{name}")
            rows.append({"scenario": scenario, "policy": name, **metrics(x, scenario)})
        tables["later_days"] = pd.DataFrame(rows)
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v3", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--later", action="store_true")
    a = p.parse_args()
    tables = collect(a.v3, a.output, a.later)
    with TemporaryDirectory(dir=a.output) as tmp:
        for name, frame in tables.items():
            target = f"{name}_summary.csv"
            frame.to_csv(Path(tmp) / target, index=False)
            os.replace(Path(tmp) / target, a.output / target)
        print({k: len(v) for k, v in tables.items()})
