"""A13 E5: build the rp_fresh replay windows with brace.replay.replay.episode_windows' exact draws and arithmetic, but
column by column, so the busiest stock (NVDA, ~300 M events over 107 days) fits the DGX job's memory limit. The result
is the npz that cached_windows would write (same keys, dtypes and values); evaluation then loads it unchanged.

  BRACE_ROOT=<fresh root> PYTHONPATH=<code>/src python fresh_windows.py SPEC_JSON B
"""
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

from brace.exp.common import episode_draws
from brace.replay.replay import BURN_IN, COLS_Q, COLS_QP, events_dir
from brace.utils.common import RESULTS, load_config


def col(path, name, order):
    a = pq.read_table(path, columns=[name], filters=[("split", "==", SPLIT)]).column(name).to_numpy()
    return a if order is None else a[order]


def main(spec_path, B):
    global SPLIT
    cfg = load_config()
    spec = json.load(open(spec_path))
    SPLIT = spec["split"]
    K = cfg["data"]["K"]
    out = RESULTS / "replay_windows" / f"{spec.get('name')}_{B}.npz"
    T, _, _ = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"))
    T = T.cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(spec["seed"] + 77)
    assets = spec["assets"]
    A = len(assets)
    seg = {k: [None] * B for k in ("t", "j", "v", "q", "p")}
    q0 = np.zeros((B, 2 * K), np.float32)
    meta = np.zeros((B, 3))
    for ai, tk in enumerate(assets):
        bs = [b for b in range(B) if b % A == ai]
        if not bs:
            continue
        path = events_dir(spec["market"]) / f"events_{tk}.parquet"
        t = col(path, "t", None).astype(np.float64)
        o = np.argsort(t, kind="stable")
        order = None if np.all(o == np.arange(len(o))) else o
        if order is not None:
            t = t[order]
        del o
        day = col(path, "day", order).astype(np.int64)
        days = np.unique(day)
        bounds = {d: (t[day == d].min(), t[day == d].max()) for d in days}
        del day
        win = {}
        for b in bs:                                     # the draws, in episode_windows' order
            d = days[rng.integers(len(days))]
            lo, hi = bounds[d]
            start = rng.uniform(lo + BURN_IN, hi - T[b] - 1.0)
            w0, w1 = start - BURN_IN, start + T[b] + 1.0
            i0, i1 = np.searchsorted(t, [w0, w1])
            win[b] = (i0, i1, w0)
            meta[b] = (d, start, i1 - i0)
        for b, (i0, i1, w0) in win.items():
            seg["t"][b] = (t[i0:i1] - w0).astype(np.float32)
        del t
        aes = col(path, "aes_d", order).astype(np.float64)
        w = col(path, "w_d", order).astype(np.float64)
        tix = col(path, "tix", order).astype(np.int64)
        for b, (i0, i1, _) in win.items():
            seg["j"][b] = tix[i0:i1]
        del tix
        size = col(path, "size", order)
        for b, (i0, i1, _) in win.items():
            seg["v"][b] = (size[i0:i1] / aes[i0:i1]).astype(np.float32)
        del size
        qpre = {b: np.zeros(2 * K, np.float32) for b in win}
        qpost = {b: [] for b in win}
        for ci, (cq, cqp) in enumerate(zip(COLS_Q[:2 * K], COLS_QP[:2 * K])):
            a = col(path, cq, order)
            for b, (i0, _, _) in win.items():
                qpre[b][ci] = np.float32(a[i0] / aes[i0])
            del a
            a = col(path, cqp, order)
            for b, (i0, i1, _) in win.items():
                qpost[b].append(a[i0:i1] / aes[i0:i1])
            del a
        for b, (i0, i1, _) in win.items():
            seg["q"][b] = np.stack(qpost[b], -1).astype(np.float32)
            q0[b] = qpre[b]
        pref_pre = col(path, "pref_pre", order)
        dpref = col(path, "dpref", order)
        for b, (i0, i1, _) in win.items():
            pp0 = pref_pre[i0] / w[i0]
            post = (pref_pre[i0:i1] + dpref[i0:i1]) / w[i0:i1]
            seg["p"][b] = (post - pp0).astype(np.float32)
        del pref_pre, dpref, aes, w
        print(f"{tk}: {len(bs)} episodes, max window {int(max(m[2] for m in meta[bs]))} events", flush=True)
    lens = np.array([len(x) for x in seg["t"]])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    cat = lambda k: np.concatenate(seg[k]) if lens.sum() else np.zeros(0)
    res = {"t": cat("t"), "j": cat("j"), "v": cat("v"), "q": cat("q").reshape(-1, 2 * K), "p": cat("p"),
           "start": starts, "end": starts + lens, "q0": q0, "meta": meta}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.npz")
    np.savez(tmp, **res)
    tmp.replace(out)
    print(f"saved {out}: {int(lens.sum())} events", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
