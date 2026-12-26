"""UrgencyBench v1 (PLAN_V6_benchmark.md): build an equity venue's task (ITCH-style ten-level books) by the S1-S3 / v5
pipeline: days -> data (process_asset) -> tables -> registered windows (build_win.py) -> deep books (G1) -> deep windows
(G2) -> mirrored buy windows (G-mirror). Venue keys: ho40, bx, psx, chix (ub_registry.VENUES).

  python ub_build.py setup VENUE                             -> root folders, links, nq-style specs, <root>/days.json
  BRACE_ROOT=<root>/markets/<market> python ub_build.py data VENUE TICKER
  BRACE_ROOT=<root>/markets/<market> python ub_build.py tables VENUE
  BRACE_ROOT=<root>/markets/<market> python ub_build.py deep VENUE TICKER
  BRACE_ROOT=<root>                  python ub_build.py win VENUE DRAW      (after build_win.py <spec> 4096)
  BRACE_ROOT=<root>                  python ub_build.py mirror VENUE DRAW
"""
import copy
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ub_registry import A13, F, TASKS, VENUES, V3

U25 = A13 / "roots/u25"
KD, K, B = 10, 3, 4096


def task_of(venue):
    return next(t for t in TASKS.values() if t.get("key") == venue)


def reg_dir(v):
    return v["root"] / "markets" / v["market"] / "data/processed"


def market_cfg(v, days):
    import yaml
    from brace.data.itch import splits_from_days
    cfg = copy.deepcopy(yaml.safe_load(open(F / "configs" / "base.yaml")))
    cfg["data"].update({"itch_dir": str(v["lob"]), "assets": v["assets"], "train_assets": v["assets"], "heldout_assets": [],
                        "days": [{"date": d, "split": "oot"} for d in days]})
    cfg["data"]["splits"] = {k: [float(x[0]), float(x[1])] for k, x in splits_from_days(cfg["data"]).items()}
    return cfg


def days_of(v):
    return json.load(open(v["root"] / "days.json"))["days"]


def setup(key):
    from brace.data.itch import symbol_on
    v, t = VENUES[key], task_of(key)
    r = v["root"]
    for d in (r / "data/processed", reg_dir(v), r / "results/replay_windows", r / "logs", v["deep"]):
        d.mkdir(parents=True, exist_ok=True)
    for src, dst in ((U25 / "configs", r / "configs"), (U25 / "checkpoints", r / "checkpoints"),
                     (U25 / "results/prior", r / "results/prior"), (U25 / "configs", r / "markets" / v["market"] / "configs")):
        if not dst.exists():
            os.symlink(src, dst)
    have = [d for d in v["days"] if all((v["lob"] / f"{symbol_on(a, d)}_{d}_lob10.npz").exists() for a in v["assets"])]
    days = [d for d in have if d not in v["early_close"]]
    assert days == v["days"], (key, set(v["days"]) - set(days))
    if not (r / "days.json").exists():
        (r / "days.json").write_text(json.dumps({"days": days, "rule": "PLAN_V6: listed days with books of all assets, "
                                                 "minus early closes", "early_close": v["early_close"]}, indent=1))
    for draw, seed in t["draw_seeds"].items():
        p = t["draws"][draw]
        sp = {"name": draw, "replay": True, "market": v["market"], "split": "oot", "params": f"{v['market']}_oot",
              "family": "replay", "assets": v["assets"], "seed": seed}
        if p.exists():
            assert json.loads(p.read_text()) == sp, p
        else:
            p.write_text(json.dumps(sp))
    print(key, len(days), "days;", list(t["draws"]))


def data(key, tk):
    from brace.data.itch import process_asset
    from brace.utils import common as C
    v = VENUES[key]
    out = reg_dir(v)
    assert Path(C.DATA_PROC).resolve() == out.resolve(), C.DATA_PROC
    p, mp = out / f"events_{tk}.parquet", out / f"meta_{tk}.json"
    if p.exists() and mp.exists():
        print(f"{tk}: cached")
        return
    r = process_asset(tk, market_cfg(v, days_of(v)))
    cols = [c for c in r["events"].columns if c != "grp"]
    tmp = p.with_suffix(".tmp.parquet")
    r["events"][cols].to_parquet(tmp, index=False)
    tmp.replace(p)
    C.save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
    print(f"UB_DATA_DONE {key} {tk} {r['stats'].get('n_events_qr')} QR events", flush=True)


def tables(key):
    import torch
    from brace.calib import fit as F_
    v = VENUES[key]
    out = v["root"] / f"data/processed/sim_params_{v['market']}_oot.pt"
    tab, ex = F_.build_tables(market_cfg(v, days_of(v)), split="oot", assets=v["assets"])
    torch.save({"tables": tab}, out)
    print(f"saved {out}: {tab.names}", flush=True)


def deep(key, tk):
    from brace.v3.depth import build_deep_lowmem
    v = VENUES[key]
    p = v["deep"] / f"deep_{tk}.npz"
    if p.exists():
        print(f"{tk}: exists")
        return
    r = build_deep_lowmem(tk, reg_dir(v) / f"events_{tk}.parquet", market_cfg(v, days_of(v)), v["deep"])
    (v["deep"] / f"deep_{tk}.json").write_text(json.dumps(r["gate"], indent=1))
    print(tk, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    tmp = v["deep"] / f".deep_{tk}.tmp.npz"
    np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
    tmp.replace(p)
    for k in ("dq", "dqp"):
        (v["deep"] / f".deep_{tk}.{k}.npy").unlink(missing_ok=True)


def win(key, draw):
    from brace.replay.replay import BURN_IN
    from brace.v3.depth import deep_windows_lowmem
    v, t = VENUES[key], task_of(key)
    spec = json.loads(t["draws"][draw].read_text())
    with np.load(v["root"] / f"results/replay_windows/{draw}_{B}.npz") as z:
        w = {k: z[k] for k in z.files}
    r = deep_windows_lowmem(spec, w, reg_dir(v), v["deep"], B, BURN_IN)
    (v["deep"] / f"deepwin_{draw}_{B}.json").write_text(json.dumps(r["gate"], indent=1))
    print(draw, r["gate"], flush=True)
    if not r["gate"]["pass"]:
        sys.exit(2)
    np.savez(v["deep"] / f"deepwin_{draw}_{B}.npz", qd=r["qd"], q0d=r["q0d"])


def rel_diff(a, b, chunk=20_000_000):
    """max |a - b| / |b| (0 where both are 0, inf where only b is 0), in chunks of rows."""
    m = 0.0
    for s in range(0, len(b), chunk):
        x, y = np.asarray(a[s:s + chunk], np.float64), np.asarray(b[s:s + chunk], np.float64)
        d = np.abs(x - y)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(d == 0, 0.0, d / np.abs(y))
        m = max(m, float(r.max()))
    return m


def mirror(key, draw):
    """As v4d_build.py: buy windows by mirroring the sell windows (x1_mirror.mirror) and the deep halves (gate G-mirror)."""
    sys.path.insert(0, str(A13 / "scripts"))
    from v4d_build import DEEP_IDX, mirror_deep
    from x1_mirror import mirror as mir
    v = VENUES[key]
    root, dd, name = v["root"] / "results/replay_windows", v["deep"], f"{draw}_mbuy"
    with np.load(root / f"{draw}_{B}.npz") as z:
        w = {k: z[k] for k in z.files}
    assert w["q"].shape[1] == 2 * K and w["j"].max() <= 4 * K + 1, "unexpected window layout"
    mw = mir(w, K)
    back = mir(mw, K)
    gate = {"draw": draw, "name": name, "involution_windows": all(np.array_equal(w[k], back[k]) for k in w)}
    dst = root / f"{name}_{B}.npz"
    if not dst.exists():
        tmp = root / f".{name}_{B}.{os.getpid()}.npz"
        np.savez(tmp, **mw)
        os.replace(tmp, dst)
    with np.load(dst) as z:
        gate["written_windows_equal"] = all(np.array_equal(z[k], mw[k]) for k in mw)
    with np.load(dd / f"deepwin_{draw}_{B}.npz") as z:
        qd, q0d = z["qd"], z["q0d"]
    gate["sell_levels123_max_abs_diff"] = float(np.abs(qd[:, DEEP_IDX] - w["q"]).max())
    mqd, mq0d = mirror_deep(qd), mirror_deep(q0d)
    gate["involution_deep"] = bool(np.array_equal(mirror_deep(mqd), qd) and np.array_equal(mirror_deep(mq0d), q0d))
    gate["buy_levels123_max_abs_diff"] = float(np.abs(mqd[:, DEEP_IDX] - mw["q"]).max())
    if key == "crypto":                   # amendment 3: fractional sizes, float32 double rounding -> relative tolerance
        gate["sell_levels123_max_rel_diff"] = rel_diff(qd[:, DEEP_IDX], w["q"])
        gate["buy_levels123_max_rel_diff"] = rel_diff(mqd[:, DEEP_IDX], mw["q"])
    del qd, q0d
    ddst = dd / f"deepwin_{name}_{B}.npz"
    if not ddst.exists():
        tmp = dd / f".deepwin_{name}_{B}.{os.getpid()}.npz"
        np.savez(tmp, qd=mqd, q0d=mq0d)
        os.replace(tmp, ddst)
    lv = (gate["buy_levels123_max_rel_diff"] <= 1e-6 and gate["sell_levels123_max_rel_diff"] <= 1e-6 if key == "crypto"
          else gate["buy_levels123_max_abs_diff"] <= 1e-6)
    gate["pass"] = bool(gate["involution_windows"] and gate["written_windows_equal"] and gate["involution_deep"] and lv)
    (dd / f"deepwin_{name}_{B}.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate), flush=True)
    if not gate["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    {"setup": setup, "data": data, "tables": tables, "deep": deep, "win": win, "mirror": mirror}[mode](*args)
