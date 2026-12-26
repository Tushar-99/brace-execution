"""v3: build a replay set's episode windows with bounded memory (the same file brace.replay.replay.cached_windows writes).

  python build_win.py SPEC_JSON B                 -> $BRACE_ROOT/results/replay_windows/<name>_<B>.npz (under the set's lock)
  python build_win.py SPEC_JSON B --check FILE    -> build in memory and compare with an existing window file, byte for byte

episode_windows (brace.replay.replay) keeps numpy views of every asset's full event table in its segments (j, v, q), so all
16 tables stay alive until the final concatenate: a 30-minute fresh build peaked at 166 GB and several builds were killed on
shared nodes (2 Dec). Here each slice is copied, so one asset's table is alive at a time. The numbers are unchanged: the
same rng draws in the same order, the same slices, and np.concatenate copied the same values before.
"""
import json
import os
import sys
import threading
import time

import numpy as np


def episode_windows_lowmem(spec, assets, B, T, K, seed):
    from brace.replay.replay import BURN_IN, _read_asset
    rng = np.random.default_rng(seed)
    T = T.cpu().numpy().astype(np.float64)
    A = len(assets)
    seg = {k: [None] * B for k in ("t", "j", "v", "q", "p")}
    q0 = np.zeros((B, 2 * K), np.float32)
    meta = np.zeros((B, 3))
    for ai, tk in enumerate(assets):
        bs = [b for b in range(B) if b % A == ai]
        if not bs:
            continue
        ev = _read_asset(spec["market"], tk, spec["split"], K)
        days = np.unique(ev["day"])
        bounds = {d: (ev["t"][ev["day"] == d].min(), ev["t"][ev["day"] == d].max()) for d in days}
        for b in bs:
            d = days[rng.integers(len(days))]
            lo, hi = bounds[d]
            start = rng.uniform(lo + BURN_IN, hi - T[b] - 1.0)
            w0, w1 = start - BURN_IN, start + T[b] + 1.0
            i0, i1 = np.searchsorted(ev["t"], [w0, w1])
            pref0 = ev["pref_pre"][i0]
            seg["t"][b] = (ev["t"][i0:i1] - w0).astype(np.float32)
            seg["j"][b] = ev["tix"][i0:i1].copy()
            seg["v"][b] = ev["v"][i0:i1].copy()
            seg["q"][b] = ev["q_post"][i0:i1].copy()
            seg["p"][b] = (ev["pref_post"][i0:i1] - pref0).astype(np.float32)
            q0[b] = ev["q_pre"][i0]
            meta[b] = (d, start, i1 - i0)
        del ev
        print(f"{tk}: {len(bs)} episodes", flush=True)
    lens = np.array([len(x) for x in seg["t"]])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    cat = lambda k: np.concatenate(seg[k]) if lens.sum() else np.zeros(0)
    return {"t": cat("t"), "j": cat("j"), "v": cat("v"), "q": cat("q").reshape(-1, 2 * K), "p": cat("p"),
            "start": starts, "end": starts + lens, "q0": q0, "meta": meta}


def episode_windows_gather(spec, assets, B, T, K, seed):
    """episode_windows with ~1 column of one asset in memory: t and day are read in full (the draws need them), every
    other column is read alone and only the episodes' rows are kept. The arithmetic of brace.replay.replay._read_asset is
    elementwise, so applying it to the gathered rows gives the same numbers (checked byte for byte with --check)."""
    import pyarrow.parquet as pq
    from brace.replay.replay import BURN_IN, COLS_Q, COLS_QP, events_dir
    rng = np.random.default_rng(seed)
    T = T.cpu().numpy().astype(np.float64)
    A = len(assets)
    seg = {k: [None] * B for k in ("t", "j", "v", "q", "p")}
    q0 = np.zeros((B, 2 * K), np.float32)
    meta = np.zeros((B, 3))
    for ai, tk in enumerate(assets):
        bs = [b for b in range(B) if b % A == ai]
        if not bs:
            continue
        f = events_dir(spec["market"]) / f"events_{tk}.parquet"
        col = lambda c: pq.read_table(f, columns=[c], filters=[("split", "==", spec["split"])]).column(c).to_numpy()
        t_raw = col("t")
        o = np.argsort(t_raw, kind="stable")
        perm = not np.all(o == np.arange(len(o)))
        t = (t_raw[o] if perm else t_raw).astype(np.float64)
        del t_raw
        day = col("day")
        day = (day[o] if perm else day).astype(np.int64)
        days = np.unique(day)
        bounds = {d: (t[day == d].min(), t[day == d].max()) for d in days}
        del day
        win = []
        for b in bs:
            d = days[rng.integers(len(days))]
            lo, hi = bounds[d]
            start = rng.uniform(lo + BURN_IN, hi - T[b] - 1.0)
            w0, w1 = start - BURN_IN, start + T[b] + 1.0
            i0, i1 = np.searchsorted(t, [w0, w1])
            seg["t"][b] = (t[i0:i1] - w0).astype(np.float32)
            meta[b] = (d, start, i1 - i0)
            win.append((b, int(i0), int(i1)))
        del t
        rows = np.concatenate([np.arange(i0, i1) for _, i0, i1 in win])        # sorted-order rows of all episodes
        first = np.array([i0 for _, i0, _ in win])
        src = o[rows] if perm else rows                                        # file-order rows
        src0 = o[first] if perm else first
        del o
        g = {}
        for c in ["tix", "size", "aes_d", "w_d", "dpref", "pref_pre"] + COLS_QP[:2 * K]:
            x = col(c)
            g[c] = x[src]
            if c in ("aes_d", "w_d", "pref_pre"):
                g[c + "@0"] = x[src0]
            del x
        for c in COLS_Q[:2 * K]:
            x = col(c)
            g[c + "@0"] = x[src0]
            del x
        aes, w = g["aes_d"].astype(np.float64), g["w_d"].astype(np.float64)
        aes0, w0_ = g["aes_d@0"].astype(np.float64), g["w_d@0"].astype(np.float64)
        tix = g["tix"].astype(np.int64)
        v = (g["size"] / aes).astype(np.float32)
        qpost = np.stack([g[c] / aes for c in COLS_QP[:2 * K]], -1).astype(np.float32)
        ppost = (g["pref_pre"] + g["dpref"]) / w
        pref0 = g["pref_pre@0"] / w0_
        qpre0 = np.stack([g[c + "@0"] / aes0 for c in COLS_Q[:2 * K]], -1).astype(np.float32)
        pos = 0
        for k, (b, i0, i1) in enumerate(win):
            n = i1 - i0
            sl = slice(pos, pos + n)
            seg["j"][b], seg["v"][b], seg["q"][b] = tix[sl], v[sl], qpost[sl]
            seg["p"][b] = (ppost[sl] - pref0[k]).astype(np.float32)
            q0[b] = qpre0[k]
            pos += n
        del g, aes, w, tix, v, qpost, ppost
        print(f"{tk}: {len(bs)} episodes, {len(rows)} rows", flush=True)
    lens = np.array([len(x) for x in seg["t"]])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    cat = lambda k: np.concatenate(seg[k]) if lens.sum() else np.zeros(0)
    return {"t": cat("t"), "j": cat("j"), "v": cat("v"), "q": cat("q").reshape(-1, 2 * K), "p": cat("p"),
            "start": starts, "end": starts + lens, "q0": q0, "meta": meta}


def main():
    import harness as H
    from brace.exp.common import episode_draws
    from brace.utils.common import RESULTS
    spec = json.load(open(sys.argv[1]))
    B = int(sys.argv[2])
    check = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--check" else None
    cfg = H.load_config()
    p = RESULTS / "replay_windows" / f"{spec.get('win_name') or spec.get('name', spec['market'] + '_' + spec['split'])}_{B}.npz"
    lock = p.with_suffix(".lock")
    if not check:
        if p.exists():
            print(f"{p} exists: nothing to do", flush=True)
            return
        lock.touch()                                 # hold the set's lock (cached_windows waiters take over after 3 h)
        stop = threading.Event()
        threading.Thread(target=lambda: [lock.touch() for _ in iter(lambda: stop.wait(300), True)], daemon=True).start()
    t0 = time.time()
    T, _, _ = episode_draws(cfg, B, spec["seed"], horizons=spec.get("horizons"), q_range=spec.get("q_range"))
    builder = episode_windows_gather if os.environ.get("V3_WIN_BUILDER", "gather") == "gather" else episode_windows_lowmem
    win = builder(spec, spec["assets"], B, T, cfg["data"]["K"], seed=spec["seed"] + 77)
    print(f"built {spec['name']} B={B}: {int(win['meta'][:, 2].sum())} events in {time.time() - t0:.0f} s", flush=True)
    if check:
        z = np.load(check)
        bad = [k for k in z.files if not (z[k].dtype == win[k].dtype and z[k].shape == win[k].shape
                                          and np.array_equal(z[k], win[k]))]
        print(f"check vs {check}: {'IDENTICAL' if not bad and set(z.files) == set(win) else 'DIFFERENT ' + str(bad)}",
              flush=True)
        sys.exit(0 if not bad else 3)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.npz")
    np.savez(tmp, **win)
    tmp.replace(p)
    stop.set()
    lock.unlink(missing_ok=True)
    print(f"wrote {p} ({p.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
