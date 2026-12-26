"""PLAN_V6 amendment 4: rebuild one deep book to a separate folder, read it back, rebuild the task's deep windows and buy
mirrors from it, and compare them bitwise with the files the runs used.

  python ub_rebuild_cmp.py KEY ASSET   KEY: a ub_registry venue (psx, ...), fresh (IEX-26) or nq (NQ)
  -> roots/<KEY>_deep_rb[_<ASSET>]/deep_<ASSET>.npz and compare_<ASSET>.json (one folder per asset for fresh / nq)

  UB_WORK=/dev/shm/...  build, read back and rebuild the windows in a node-local folder, then copy the book (sha256
  recorded) to the shared folder. Memory-mapped writes to the shared GlusterFS (FUSE) folder lost pages in large books
  (the first INTC rebuild, 191935, read back with 2,844 wrong rows); the copy is checked from another node afterwards.
"""
import hashlib
import shutil
import json
import os
import subprocess
import sys

import numpy as np
from pathlib import Path

from ub_build import B, market_cfg, days_of, reg_dir
from ub_registry import TASKS, V3, VENUES


A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")


def profile(key):
    """(registered events dir, market config, deep dir, registered windows dir, {draw: spec}, assets) of a book family."""
    if key in VENUES:
        v = VENUES[key]
        t = next(t for t in TASKS.values() if t.get("key") == key)
        return reg_dir(v), market_cfg(v, days_of(v)), v["deep"], v["root"] / "results/replay_windows", \
            {d: Path(s) for d, s in t["draws"].items()}, v["assets"]
    if key == "fresh":                   # IEX-26 (v3 deep_build.py / deep_windows.py; v4b, v4d)
        from fresh_build import DAYS_JSON, market_cfg as fcfg
        draws = {d: A13 / f"tasks/{d}_spec.json" for d in ("rp_fresh", "rp_fresh2", "rp_fresh3", "rp_fresh4")}
        return A13 / "roots/fresh/markets/iexfresh/data/processed", fcfg(json.load(open(DAYS_JSON))["days"]), \
            V3 / "roots/fresh_deep", A13 / "roots/fresh/results/replay_windows", draws, TASKS["IEX-26"]["assets"]
    if key == "nq":                      # NQ (v5_build.py)
        import v5_build as V5
        draws = {d: V3 / f"tasks/v5_{d}_spec.json" for d in ("rp_nq", "rp_nqb", "rp_nqc")}
        return V5.REG, V5.market_cfg(json.load(open(V5.DAYS_JSON))["days"]), V3 / "roots/nq_deep", \
            V3 / "roots/nq_v5/results/replay_windows", draws, TASKS["NQ"]["assets"]
    raise KeyError(key)


def main(key, asset):
    from brace.replay.replay import BURN_IN
    from brace.v3.depth import build_deep_lowmem, deep_windows_lowmem
    sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
    from v4d_build import mirror_deep
    REG, cfg, old, WIN, draws, assets = profile(key)
    new = V3 / (f"roots/{key}_deep_rb" if key in VENUES else f"roots/{key}_deep_rb_{asset}")
    new.mkdir(exist_ok=True)
    wd = Path(os.environ["UB_WORK"]) if os.environ.get("UB_WORK") else new    # where the book is built and read
    wd.mkdir(parents=True, exist_ok=True)
    res = {"venue": key, "asset": asset, "old": str(old), "new": str(new), "work": str(wd)}
    p = wd / f"deep_{asset}.npz"
    if not p.exists():
        r = build_deep_lowmem(asset, REG / f"events_{asset}.parquet", cfg, wd)
        res["G1"] = r["gate"]
        assert r["gate"]["pass"], r["gate"]
        tmp = wd / f".deep_{asset}.tmp.npz"
        np.savez(tmp, dq=r["dq"], dqp=r["dqp"])
        del r
        tmp.replace(p)
        for k in ("dq", "dqp"):
            (wd / f".deep_{asset}.{k}.npy").unlink(missing_ok=True)
    rb = subprocess.run([sys.executable, "ub_readback.py", str(p), str(REG / f"events_{asset}.parquet"),
                         str(new / f"deep_{asset}_readback.json")], capture_output=True, text=True)
    res["readback"] = json.loads((new / f"deep_{asset}_readback.json").read_text())
    res["readback"].pop("first_bad_rows", None)
    assert rb.returncode == 0 and res["readback"]["pass"], rb.stdout + rb.stderr
    for a in assets:                               # the other books (read back exactly) are linked unchanged
        if a != asset and not (wd / f"deep_{a}.npz").exists():
            os.symlink(old / f"deep_{a}.npz", wd / f"deep_{a}.npz")
    res["draws"] = {}
    for dr, sp in draws.items():
        spec = json.loads(open(sp).read())
        assert spec["name"] == dr and asset in spec["assets"], (dr, sp)
        with np.load(WIN / f"{dr}_{B}.npz") as z:
            w = {k: z[k] for k in z.files}
        r = deep_windows_lowmem(spec, w, REG, wd, B, BURN_IN)
        with np.load(old / f"deepwin_{dr}_{B}.npz") as z:
            oq, oq0 = z["qd"], z["q0d"]
        mb = old / f"deepwin_{dr}_mbuy_{B}.npz"
        mq, mq0 = (None, None)
        if mb.exists():
            with np.load(mb) as z:
                mq, mq0 = z["qd"], z["q0d"]
        d = {"G2": r["gate"], "qd_equal": bool(np.array_equal(r["qd"], oq)), "q0d_equal": bool(np.array_equal(r["q0d"], oq0)),
             "qd_max_abs_diff": float(np.abs(r["qd"] - oq).max()), "q0d_max_abs_diff": float(np.abs(r["q0d"] - oq0).max()),
             "q0d_rows_differing": int((r["q0d"] != oq0).any(1).sum()),
             "buy_qd_equal": None if mq is None else bool(np.array_equal(mirror_deep(r["qd"]), mq)),
             "buy_q0d_equal": None if mq0 is None else bool(np.array_equal(mirror_deep(r["q0d"]), mq0))}
        d["identical"] = bool(d["qd_equal"] and d["q0d_equal"] and d["buy_qd_equal"] is not False
                              and d["buy_q0d_equal"] is not False)
        np.savez(new / f"deepwin_{dr}_{asset}_{B}.npz", qd=r["qd"], q0d=r["q0d"])
        res["draws"][dr] = d
        print(dr, json.dumps(d), flush=True)
    res["all_identical"] = all(d["identical"] for d in res["draws"].values())
    if wd != new:                                  # copy the checked book to the shared folder; verified from another node
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 26), b""):
                h.update(b)
        res["sha256"] = h.hexdigest()
        tmp = new / f".deep_{asset}.copy.npz"
        shutil.copyfile(p, tmp)
        tmp.replace(new / f"deep_{asset}.npz")
        res["copied_to"] = str(new / f"deep_{asset}.npz")
    (new / f"compare_{asset}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("venue", "asset", "all_identical")}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
