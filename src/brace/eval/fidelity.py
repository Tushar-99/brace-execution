"""On-manifold fidelity (E1): stylised-fact distances (LOB-Bench-style) and a discriminator score
between real test-period event streams and simulated background flow (no agent)."""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from brace.calib.seqdata import asset_sequence
from brace.data.lobster import load_events


def real_stream(ticker, split, K, aes_units=True):
    ev, meta, _ = load_events(ticker, split=split)
    sub = ev[(ev["split"] == split) & (ev["tix"] >= 0)]
    t = sub["t"].values
    _a = sub["aes_d"].values if "aes_d" in sub else meta.aes        # v2: AES and coarse tick of the event's day
    _w = sub["w_d"].values if "w_d" in sub else meta.w
    return {"day": sub["day"].values if "day" in sub else np.zeros(len(sub), int),          # v2: returns within days
            "dt": np.r_[0.0, np.diff(t)], "j": sub["tix"].values, "v": sub["su"].values,
            "b1": sub["q0"].values / _a, "a1": sub[f"q{K}"].values / _a,
            "pref": (sub["pref_pre"].values + sub["dpref"].values) / _w, "t": t}


@torch.no_grad()
def sim_stream(env, seconds: float, record_len: int):
    """Background-only simulation with in-graph event recording; returns per-env streams."""
    s = env.sim
    s.record_len = record_len
    s.rec = None
    s.graph = None                       # recapture with recording enabled
    env.T = torch.full((env.B,), seconds, device=env.dev)
    s.reset()
    s.run_until(torch.full((env.B,), seconds, device=env.dev), cap=record_len)
    R = s.rec.cpu().numpy()                                         # [6, L, B]
    n = int(min(s.rec_i.item(), record_len))
    out = []
    for b in range(env.B):
        dt, j, v, b1, a1, pref = (R[i, :n, b] for i in range(6))
        ok = j >= 0
        # waiting time of a valid event = time since the previous valid event (null steps accumulate)
        tt = np.cumsum(np.abs(dt))
        tv = tt[ok]
        out.append({"dt": np.r_[0.0, np.diff(tv)], "j": j[ok].astype(int), "v": v[ok], "b1": b1[ok], "a1": a1[ok],
                    "pref": pref[ok], "t": tv, "asset": int(env.asset[b])})
    s.record_len = 0
    s.graph = None
    return out


def concat_streams(streams):
    keys = ("dt", "j", "v", "b1", "a1", "pref")
    return {k: np.concatenate([s[k] for s in streams]) for k in keys} | \
        {"ret1m": np.concatenate([_returns(s, 60.0) for s in streams]),
         "ret10s": np.concatenate([_returns(s, 10.0) for s in streams])}          # v2: 10-s returns too


def _returns(s, step):
    if "day" in s and len(np.unique(s["day"])) > 1:        # v2: never across the gap between two days
        return np.concatenate([_returns({"t": s["t"][s["day"] == d], "pref": s["pref"][s["day"] == d]}, step)
                               for d in np.unique(s["day"])])
    t, p = s["t"], s["pref"]
    if len(t) < 3:
        return np.zeros(0)
    grid = np.arange(t[0], t[-1], step)
    idx = np.searchsorted(t, grid, side="right") - 1
    idx = idx[idx >= 0]
    return np.diff(p[idx])


def stylised_stats(st):
    b1, a1 = st["b1"], st["a1"]
    return {"log_dt": np.log10(np.clip(st["dt"], 1e-6, None)), "depth_best": np.r_[b1, a1],
            "imbalance": (b1 - a1) / np.maximum(b1 + a1, 1e-9), "returns_1m": st["ret1m"],
            "returns_10s": st.get("ret10s", np.zeros(0)),
            "size": st["v"], "type": st["j"], "spread_gap": ((b1 <= 0) | (a1 <= 0)).astype(float)}


def distances(real, sim, nT):
    R, S = stylised_stats(real), stylised_stats(sim)
    out = {}
    for k in ("log_dt", "depth_best", "imbalance", "returns_1m", "returns_10s", "size"):
        if len(S[k]) == 0 or len(R[k]) == 0:
            out[k] = np.nan
            continue
        sd = np.std(R[k]) + 1e-9
        out[k] = wasserstein_distance(R[k] / sd, S[k] / sd)       # scale-free W1
    hr = np.bincount(R["type"], minlength=nT) / len(R["type"])
    hs = np.bincount(S["type"], minlength=nT) / max(len(S["type"]), 1)
    out["type_l1"] = float(np.abs(hr - hs).sum())
    out["spread_gap"] = abs(R["spread_gap"].mean() - S["spread_gap"].mean())
    return out


def window_features(st, w=50, K=3):
    n = len(st["j"]) // w
    if n == 0:
        return np.zeros((0, 10))
    f = []
    for i in range(n):
        sl = slice(i * w, (i + 1) * w)
        j = st["j"][sl]
        kind = np.where(j < 2 * K, 0, np.where(j < 4 * K, 1, 2))
        ld = np.log10(np.clip(st["dt"][sl], 1e-6, None))
        b1, a1 = st["b1"][sl], st["a1"][sl]
        f.append([np.mean(kind == 0), np.mean(kind == 1), np.mean(kind == 2), ld.mean(), ld.std(),
                  np.log1p(b1).mean(), np.log1p(a1).mean(), np.abs((b1 - a1) / np.maximum(b1 + a1, 1e-9)).mean(),
                  np.count_nonzero(np.diff(st["pref"][sl])), np.log1p(st["v"][sl]).mean()])
    return np.array(f)


def discriminator_auc(real, sim, seed=0, max_n=3000):
    Xr, Xs = window_features(real), window_features(sim)
    n = min(len(Xr), len(Xs), max_n)
    if n < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    Xr = Xr[rng.choice(len(Xr), n, replace=False)]
    Xs = Xs[rng.choice(len(Xs), n, replace=False)]
    X = np.r_[Xr, Xs]
    y = np.r_[np.ones(n), np.zeros(n)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return float(cross_val_score(clf, X, y, cv=5, scoring="roc_auc").mean())
