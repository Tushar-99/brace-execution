"""Evaluate previously frozen policies on a newly recovered IEX day using earlier asset constants."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from brace.data.itch import day_events
from brace.data.lobster import type_index
from brace.v3.depth import _eta, make_deep_sim_class
from eval_deep import env_from_arrays
from execution_audit import audit_class, run
from w1c_build import ASSETS

TIMES = (36000, 39600, 46800, 50400)
HORIZONS = (180, 360, 180, 360)
DAYS = ("2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25")
VISIBLE = [0, 1, 2, 10, 11, 12]


def encode(types):
    out = np.full(len(types), -1, dtype=np.int64)
    for side in ("bid", "ask"):
        for k in ("L", "C", "M"):
            levels = (1,) if k == "M" else (1, 2, 3)
            for level in levels:
                out[(types.kind == k) & (types.side == side) & (types.level == level)] = type_index(k, side, level, 3)
    return out


def stock_segments(path, meta_path, dcfg, day):
    meta = json.loads(meta_path.read_text())["meta"]
    if max(meta["date"].split("+")) >= day or meta["tick"] != dcfg["tick"]:
        raise ValueError(f"Asset constants disagree with evaluation date or tick for {path}")
    w, aes = int(meta["w"]), float(meta["aes"])
    if w < 1 or not np.isfinite(aes) or aes <= 0:
        raise ValueError(f"Invalid constants in {meta_path}")
    with np.load(path, allow_pickle=False) as raw:
        msg = pd.DataFrame({k: raw[k] for k in ("time", "type", "oid", "size", "price", "dir")})
        book = raw["ob"]
    t = msg.time.to_numpy()
    segments = []
    for start, duration in zip(TIMES, HORIZONS):
        origin = start - 20
        lo, hi = np.searchsorted(t, [origin - 300, start + duration + 1])
        ev, _, _ = day_events(msg.iloc[lo:hi], book[lo:hi], dict(dcfg, K=10), w, _eta(w, dcfg))
        ts = ev.t.to_numpy()
        i = int(np.searchsorted(ts, origin))
        if i == 0:
            raise ValueError(f"No previous quote for {path} at {origin}")
        post = (ev.pref_pre + ev.dpref).to_numpy() / w
        q = (ev[[f"qp{j}" for j in range(20)]].to_numpy() / aes).astype(np.float32)
        e = ev.iloc[i:]
        segments.append({"t": (ts[i:] - origin).astype(np.float32), "j": encode(e),
                         "p": (post[i:] - post[i - 1]).astype(np.float32),
                         "v": (e["size"].to_numpy() / aes).astype(np.float32), "qd": q[i:], "q0d": q[i-1]})
    return segments


@torch.no_grad()
def main():
    import harness as H
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day")
    p.add_argument("output", type=Path)
    p.add_argument("--books", type=Path, default=Path("/wd/users/s24124/BRACE/data/iex/lobster"))
    p.add_argument("--old-market", type=Path, default=Path("/wd/users/s24124/BRACE_v2/review_A13/roots/fresh/markets/iexfresh/data/processed"))
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    args = p.parse_args()
    cfg = H.load_config()
    by_stock = [stock_segments(args.books / f"{s}_{args.day}_lob10.npz", args.old_market / f"meta_{s}.json",
                               cfg["data"], args.day) for s in ASSETS]
    segments = [stock[t] for t in range(len(TIMES)) for stock in by_stock]
    b = len(segments)
    params = H.load_params("iexfresh_oot", device=H.DEVICE)
    spec = {"assets": ASSETS, "seed": int(args.day.replace("-", "")) % 10000}
    qd = np.concatenate([s["qd"] for s in segments])
    q0d = np.stack([s["q0d"] for s in segments])
    end = np.cumsum([len(s["t"]) for s in segments])
    win = {k: np.concatenate([s[k] for s in segments]) for k in ("t", "j", "p", "v")}
    win.update(q=qd[:, VISIBLE].copy(), q0=q0d[:, VISIBLE].copy(), start=np.r_[0, end[:-1]], end=end,
               meta=np.column_stack([np.full(b, int(args.day.replace("-", ""))), np.repeat(TIMES, len(ASSETS)), np.diff(np.r_[0, end])]))
    selection = json.loads(args.selection.read_text())
    fit = json.loads(args.fit.read_text())["stocks"]
    names = [selection["ac_val"]["policy"]] + [f"trun:w1c_{selection['arm']}_s{i}_it{selection['iteration']}" for i in range(10)]
    draws = (torch.tensor(np.repeat(HORIZONS, len(ASSETS)), dtype=torch.float32),
             torch.full((b,), 0.001), torch.full((b,), H.kappa_range()["k_ref"]))
    rows = []
    for scenario in ("calibrated", "limits", "paced"):
        cls = audit_class(make_deep_sim_class(H.ImpactReplaySim), fit, scenario)
        env = env_from_arrays(H, cfg, spec, params, win, {"qd": qd, "q0d": q0d}, cls)
        for name in names:
            frame = run(H.policy_from(name), env, draws, scenario)
            frame["scenario"], frame["policy"], frame["start_second"] = scenario, name, win["meta"][:, 1]
            rows.append(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        path = Path(tmp) / "episodes.parquet"
        pd.concat(rows, ignore_index=True).to_parquet(path, index=False)
        os.replace(path, args.output / f"{args.day}.parquet")


if __name__ == "__main__":
    main()
