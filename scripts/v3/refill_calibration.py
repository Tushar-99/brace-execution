"""Fit stock-specific depletion half-lives on earlier days and score later stock-days.

Usage: refill_calibration.py measure STOCK OUT or refill_calibration.py fit OUT
Use the W1c training days (every fifth day) and all W1c validation days. Fit only
to training observations. Each eligible day and positive lag has equal weight.
The fixed bid band is ten ticks wide and observable down to ten book levels.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

import numpy as np

from resilience import TAUS, band_depth
from w1c_build import ASSETS, DAYS_JSON, LOB

LIVES = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, float("inf")]


def save(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def measure_day(path, rng):
    with np.load(path, allow_pickle=False) as tape:
        t, kind, side, size, ob = (tape[k] for k in ("time", "type", "dir", "size", "ob"))
    if not len(t) or np.any(t[1:] < t[:-1]):
        raise ValueError(f"Invalid chronology in {path}")
    start = 34200 + 900
    stop = min(57600 - 900, t[-1]) - TAUS[-1]
    hits = np.flatnonzero((kind == 4) & (side == 1) & (t >= start) & (t < stop))
    if len(hits) < 20:
        return None
    first = np.r_[0, 1 + np.flatnonzero(np.diff(t[hits]) > 0)]
    sizes = np.add.reduceat(size[hits].astype(np.float64), first)
    trades = t[hits[first[sizes >= np.quantile(sizes, 0.90)]]]
    # Paired controls at uniform clock times in the same fifteen-minute band.
    blocks = start + 900 * np.floor((trades - start) / 900)
    controls = rng.uniform(blocks, np.minimum(blocks + 900, stop))
    curves, valid = [], np.ones(len(trades), dtype=bool)
    for at in (trades, controls):
        pre = np.searchsorted(t, at, side="left") - 1
        valid &= pre >= 0
        pre = pre.clip(min=0)
        hi = ob[pre, 2].astype(np.float64)
        lo = hi - 9 * 100  # integer prices at 1e-4 USD, $0.01 tick
        before = band_depth(ob, pre, lo, hi)
        valid &= (before > 0) & (hi > 0) & (ob[pre, 0] > hi)
        after = [band_depth(ob, np.searchsorted(t, at + lag, side="right") - 1, lo, hi) for lag in TAUS]
        curves.append((before - np.stack(after)) / np.maximum(before, 1))
    if not valid.any():
        return None
    return {"pairs": int(valid.sum()), "excess": (curves[0] - curves[1])[:, valid].mean(axis=1).tolist()}


def measure(ticker, out):
    days = json.loads(DAYS_JSON.read_text())
    if set(days["train"]) & set(days["val"]):
        raise ValueError("Training and validation dates overlap")
    rows = []
    for split, dates in (("train", days["train"][::5]), ("val", days["val"])):
        for day in dates:
            rng = np.random.default_rng(zlib.crc32((ticker + day).encode()))
            curve = measure_day(LOB / f"{ticker}_{day}_lob10.npz", rng)
            rows.append({"split": split, "day": day, "curve": curve})
    save(out / f"{ticker}.json", rows)


def fit(train, val):
    if not len(train) or not len(val):
        raise ValueError("Each stock needs both training and validation observations")
    curves = np.array([[1] + [0 if h == 0 else 2 ** (-tau / h) for tau in TAUS[1:]] for h in LIVES])
    # Estimate the initial impulse from training events. Ignore tau=0 when scoring
    # persistence since every candidate agrees at that instant.
    amplitude = max(0.0, float(train[:, 0].mean()))
    pred = amplitude * curves[:, 1:]
    def loss(obs):
        return np.square(obs[None, :, 1:] - pred[:, None, :]).mean(axis=(1, 2))
    best = int(loss(train).argmin())
    errors = loss(val)
    return {"half_life_seconds": "inf" if np.isinf(LIVES[best]) else LIVES[best],
            "initial_deficit": amplitude, "validation_mse": float(errors[best]),
            "instant_mse": float(errors[0]), "persistent_mse": float(errors[-1])}


def summarize(out):
    stocks = {}
    for ticker in ASSETS:
        rows = json.loads((out / f"{ticker}.json").read_text())
        subsets = [[r["curve"] for r in rows if r["split"] == s and r["curve"]] for s in ("train", "val")]
        stocks[ticker] = fit(*(np.array([r["excess"] for r in group]) for group in subsets))
        for group, name in zip(subsets, ("train", "validation")):
            stocks[ticker][name + "_stock_days"] = len(group)
            stocks[ticker][name + "_pairs"] = sum(r["pairs"] for r in group)
    save(out / "fit.json", {"lags_seconds": TAUS.tolist(), "stocks": stocks})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("measure").add_argument("ticker", choices=ASSETS)
    sub.add_parser("fit")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "measure":
        measure(args.ticker, args.out)
    else:
        summarize(args.out)
