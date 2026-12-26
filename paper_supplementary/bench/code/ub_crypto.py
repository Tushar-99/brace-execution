"""UrgencyBench v1, CRYPTO task (PLAN_V6_benchmark.md, amendment 1): 8 assets with coarse tick = raw tick on every test day.

  python ub_crypto.py setup                                       -> root, links to the study's v2 crypto events, specs
  BRACE_ROOT=roots/crypto_v6/markets/cryptov6 python ub_crypto.py tables      -> sim_params_cryptov6_test.pt (constants)
  BRACE_ROOT=roots/crypto_v6/markets/cryptov6 python ub_crypto.py deep ASSET  -> roots/crypto_deep/deep_<ASSET>.npz (G1)
then, as for the equity venues: build_win.py <spec> 4096, ub_build.py win crypto DRAW, ub_build.py mirror crypto DRAW.

The registered events are the v2 events (brace.data.tardis_v2.process_crypto_asset, K = 3), linked, not rebuilt. The deep
book repeats crypto_day and day_frame with K = 10 on each test day, row for row; gate G1 as for ITCH books.
"""
import copy
import json
import os
import sys

import numpy as np

from ub_build import U25
from ub_registry import F, TASKS, VENUES

KD, K_REG = 10, 3
V = VENUES["crypto"]
T = TASKS["CRYPTO"]
REG = V["root"] / "markets" / V["market"] / "data/processed"


def cfg_of():
    import yaml
    cfg = copy.deepcopy(yaml.safe_load(open(F / "configs" / "base.yaml")))
    cfg["data"].update({"assets": V["assets"], "train_assets": V["assets"], "heldout_assets": []})
    return cfg


def setup():
    r = V["root"]
    for d in (r / "data/processed", REG, r / "results/replay_windows", r / "logs", V["deep"]):
        d.mkdir(parents=True, exist_ok=True)
    for src, dst in ((U25 / "configs", r / "configs"), (U25 / "checkpoints", r / "checkpoints"),
                     (U25 / "results/prior", r / "results/prior"), (U25 / "configs", r / "markets" / V["market"] / "configs")):
        if not dst.exists():
            os.symlink(src, dst)
    for a in V["assets"]:
        for f in (f"events_{a}.parquet", f"meta_{a}.json"):
            if not (REG / f).exists():
                os.symlink(V["v2_events"] / f, REG / f)
        m = json.load(open(REG / f"meta_{a}.json"))["stats"]["by_day"]
        ws = {d: v["w"] for d, v in m.items() if v["split"] == "test"}
        assert sorted(ws) == V["days"] and set(ws.values()) == {1}, (a, ws)
    for draw, seed in T["draw_seeds"].items():
        p = T["draws"][draw]
        sp = {"name": draw, "replay": True, "market": V["market"], "split": "test", "params": f"{V['market']}_test",
              "family": "replay", "assets": V["assets"], "seed": seed}
        if p.exists():
            assert json.loads(p.read_text()) == sp, p
        else:
            p.write_text(json.dumps(sp))
    print("crypto:", V["assets"], list(T["draws"]))


def tables():
    import torch
    from brace.calib import fit as F_
    out = V["root"] / f"data/processed/sim_params_{V['market']}_test.pt"
    tab, ex = F_.build_tables(cfg_of(), split="test", assets=V["assets"])
    torch.save({"tables": tab}, out)
    print(f"saved {out}: {tab.names}", flush=True)


def deep(asset):
    import pyarrow.parquet as pq
    from brace.data.tardis_v2 import DAYS, LOOKBACK_US, VENUES as TV, crypto_day, day_frame, files, infer_tick
    p = V["deep"] / f"deep_{asset}.npz"
    if p.exists():
        print(f"{asset}: exists")
        return
    cfg = cfg_of()
    code, coin = asset.split("-")
    venue, syms = TV[code]
    sym = syms[coin]
    f = REG / f"events_{asset}.parquet"
    qc = [f"q{i}" for i in range(2 * K_REG)] + [f"qp{i}" for i in range(2 * K_REG)]
    dcol = pq.read_table(f, columns=["day", "split"])
    day_all, split_all = dcol.column("day").to_numpy(), dcol.column("split").to_numpy().astype(str)
    n = len(day_all)
    dq = np.lib.format.open_memmap(V["deep"] / f".deep_{asset}.dq.npy", mode="w+", dtype=np.float32, shape=(n, 2 * KD))
    dqp = np.lib.format.open_memmap(V["deep"] / f".deep_{asset}.dqp.npy", mode="w+", dtype=np.float32, shape=(n, 2 * KD))
    need = split_all == "test"
    done = np.zeros(n, bool)
    gate = {"rows": n, "test_rows": int(need.sum()), "days": 0, "max_abs_diff_shares": 0.0, "t_offset_spread": 0.0,
            "builder": "tardis_v2 K=10"}
    deep_idx = [*range(K_REG), *range(KD, KD + K_REG)]
    tick = None
    for i, (date, split) in enumerate(DAYS):
        bp, tp = files(venue, sym, date)
        if not os.path.exists(bp):
            continue
        tick = tick or infer_tick(bp)                     # as process_crypto_asset: the first available day's file
        if split != "test":
            continue
        rows_i = np.flatnonzero(day_all == i)
        if not len(rows_i):
            continue
        tb = pq.read_table(f, columns=["t", "w_d"] + qc, filters=[("day", "==", i)])
        assert tb.num_rows == len(rows_i)
        reg_t = tb.column("t").to_numpy()
        r = np.stack([tb.column(c).to_numpy() for c in qc], 1)
        rows, info = crypto_day(bp, tp, tick, date, KD, lookback_us=LOOKBACK_US[venue])
        ev, day = day_frame(rows, info, tick, KD, cfg)
        del rows
        assert len(ev) == len(rows_i), (asset, date, len(ev), len(rows_i))
        assert day["w"] == 1 and int(tb.column("w_d").to_numpy()[0]) == 1, (asset, date, day["w"])
        off = reg_t - ev["t"].values
        gate["t_offset_spread"] = max(gate["t_offset_spread"], float(off.max() - off.min()))
        a = ev[[f"q{j}" for j in range(2 * KD)]].values
        b = ev[[f"qp{j}" for j in range(2 * KD)]].values
        diff = max(float(np.abs(a[:, deep_idx] - r[:, :2 * K_REG]).max()),
                   float(np.abs(b[:, deep_idx] - r[:, 2 * K_REG:]).max()))
        gate["max_abs_diff_shares"] = max(gate["max_abs_diff_shares"], diff)
        dq[rows_i], dqp[rows_i] = a, b
        done[rows_i] = True
        gate["days"] += 1
        print(f"{asset} {date}: {len(rows_i)} rows, diff {diff}", flush=True)
        del ev, a, b, r
    dq.flush(); dqp.flush()
    gate["test_rows_done"] = int((done & need).sum())
    gate["pass"] = bool((done | ~need).all() and gate["days"] == len(V["days"]) and gate["max_abs_diff_shares"] == 0.0
                        and gate["t_offset_spread"] < 1e-6)
    (V["deep"] / f"deep_{asset}.json").write_text(json.dumps(gate, indent=1))
    print(asset, gate, flush=True)
    if not gate["pass"]:
        sys.exit(2)
    tmp = V["deep"] / f".deep_{asset}.tmp.npz"
    np.savez(tmp, dq=dq, dqp=dqp)
    del dq, dqp
    rb = readback(asset, tmp)                         # amendment 3: the written file, not the in-memory rows, must pass G1
    if not rb["pass"]:
        sys.exit(2)
    tmp.replace(p)
    for k in ("dq", "dqp"):
        (V["deep"] / f".deep_{asset}.{k}.npy").unlink(missing_ok=True)


def readback(asset, path=None):
    """G1 read-back (PLAN_V6 amendment 3): levels 1-3 of the saved deep file equal float32 of the registered queues on
    every test-split row (difference 0). Rows that are all zero are counted for information (they occur where the
    registered levels are zero as well)."""
    import pyarrow.parquet as pq
    from brace.v3.depth import npz_memmap
    path = path or V["deep"] / f"deep_{asset}.npz"
    f = REG / f"events_{asset}.parquet"
    qc = [f"q{i}" for i in range(2 * K_REG)] + [f"qp{i}" for i in range(2 * K_REG)]
    deep_idx = [*range(K_REG), *range(KD, KD + K_REG)]
    dcol = pq.read_table(f, columns=["day", "split"])
    day_all, split_all = dcol.column("day").to_numpy(), dcol.column("split").to_numpy().astype(str)
    dq, dqp = npz_memmap(path, "dq"), npz_memmap(path, "dqp")
    g = {"asset": asset, "file": str(path), "test_rows": int((split_all == "test").sum()), "rows_checked": 0,
         "max_abs_diff_f32": 0.0, "rows_bad": 0, "rows_all_zero": 0}
    for i in np.unique(day_all[split_all == "test"]):
        rows_i = np.flatnonzero((day_all == i) & (split_all == "test"))
        tb = pq.read_table(f, columns=qc, filters=[("day", "==", int(i))])
        r = np.stack([tb.column(c).to_numpy() for c in qc], 1)[np.isin(np.flatnonzero(day_all == i), rows_i)]
        r = r.astype(np.float32)
        lo, hi = int(rows_i[0]), int(rows_i[-1]) + 1
        assert hi - lo == len(rows_i), "test rows of a day are not contiguous"
        a, b = np.asarray(dq[lo:hi]), np.asarray(dqp[lo:hi])
        d = np.maximum(np.abs(a[:, deep_idx] - r[:, :2 * K_REG]).max(1), np.abs(b[:, deep_idx] - r[:, 2 * K_REG:]).max(1))
        g["max_abs_diff_f32"] = max(g["max_abs_diff_f32"], float(d.max()))
        g["rows_bad"] += int((d > 0).sum())
        g["rows_all_zero"] += int(((a == 0).all(1) | (b == 0).all(1)).sum())
        g["rows_checked"] += len(rows_i)
        del a, b, r, d
    g["pass"] = bool(g["rows_checked"] == g["test_rows"] and g["max_abs_diff_f32"] == 0.0)   # all-zero rows: information only
                                                                                     # (the registered book is empty there too)
    (V["deep"] / f"deep_{asset}_readback.json").write_text(json.dumps(g, indent=1))
    print(json.dumps(g), flush=True)
    return g


if __name__ == "__main__":
    r = {"setup": setup, "tables": tables, "deep": deep, "readback": readback}[sys.argv[1]](*sys.argv[2:])
    if sys.argv[1] == "readback" and not r["pass"]:
        sys.exit(2)
