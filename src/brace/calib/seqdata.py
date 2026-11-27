"""Event sequences as tensors for maximum-likelihood fitting of intensity models.

For QR event n (type j_n, size v_n, waiting time dt_n since the previous QR event) the
intensity in force on (t_{n-1}, t_n] is evaluated at the pre-event book q_pre(n) and at the
recurrent state after event n-1. Log-likelihood (exact for piecewise-constant intensities):
    sum_n [ log lambda_{j_n} - Lambda * dt_n ].
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from brace.data.lobster import load_events
from brace.sim.core import type_layout


def asset_sequence(ticker: str, split: str, K: int, size_max: int, max_dt: float = 30.0,
                   t_range: tuple | None = None, per_day_cap: int | None = None) -> dict:
    ev, meta, _ = load_events(ticker, split=split, t_range=t_range)       # v2: rows filtered at read time
    sub = ev[(ev["split"] == split) & (ev["tix"] >= 0)]
    if per_day_cap and "day" in sub:      # v2: first per_day_cap QR events of every day (bounded fit cost, all days kept)
        sub = sub.groupby("day", sort=False).head(per_day_cap)
    if t_range is not None:
        sub = sub[(sub.t >= t_range[0]) & (sub.t < t_range[1])]
    t = sub["t"].values
    dt = np.r_[0.0, np.diff(t)].clip(0, max_dt)
    # fractional queue sizes in AES units (the simulator state is fractional too)
    _a = (sub["aes_d"].values[:, None] if "aes_d" in sub else meta.aes)   # v2: AES of the event's day
    qpre = (np.stack([sub[f"q{i}"].values for i in range(2 * K)], -1) / _a).astype(np.float32)
    qpost = (np.stack([sub[f"qp{i}"].values for i in range(2 * K)], -1) / _a).astype(np.float32)
    return {"j": sub["tix"].values.astype(np.int64), "v": sub["su"].values.astype(np.float32),
            "vb": sub["sbin"].values.astype(np.int64),
            "dt": dt.astype(np.float32), "t": t.astype(np.float64), "qpre": qpre, "qpost": qpost,
            "n": len(sub)}


def segment(seqs: list[dict], asset_ids: list[int], seg_len: int, device="cuda"):
    """Cut each asset sequence into segments of seg_len and stack into batch tensors."""
    out = {k: [] for k in ("j", "v", "vb", "dt", "qpre", "qpost", "asset")}
    for s, a in zip(seqs, asset_ids):
        n = (s["n"] // seg_len) * seg_len
        if n == 0:
            continue
        for k in ("j", "v", "vb", "dt", "qpre", "qpost"):
            arr = s[k][:n]
            out[k].append(arr.reshape(n // seg_len, seg_len, *arr.shape[1:]))
        out["asset"].append(np.full(n // seg_len, a))
    return {k: torch.as_tensor(np.concatenate(v), device=device) for k, v in out.items()}


def fake_sim(tab, q: torch.Tensor, asset: torch.Tensor, K: int):
    """Minimal object with the attributes used by rate helpers (qr_base_rates etc.)."""
    nT, qidx, kind, side = type_layout(K)
    dev = q.device
    return SimpleNamespace(tab=tab, q=q, asset=asset, K=K, nT=nT, qidx=qidx.to(dev),
                           kind_of=kind.to(dev), side_of=side.to(dev), dev=dev, B=q.shape[0],
                           ar=torch.arange(q.shape[0], device=dev),
                           flow_ema=torch.zeros(q.shape[0], device=dev),
                           tsl_trade=torch.zeros(q.shape[0], device=dev),
                           last_type=torch.full((q.shape[0],), -1, dtype=torch.long, device=dev))
