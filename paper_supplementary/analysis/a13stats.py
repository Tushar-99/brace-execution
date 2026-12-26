"""A13 statistics (PLAN.md): episodes of the replay sets with their calendar trading days, weighted mean and CVaR95,
and the two-way bootstrap (trading days resampled within period and shared across sets; training seeds resampled
within method). With all weights 1 the statistics equal the study's (mean; mean of the worst ceil(5 %) orders).
"""
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
STUDY_EP = F / "results" / "episodes"
WIN = F / "results" / "replay_windows"
A13 = Path("/wd/users/s24124/BRACE_v2/review_A13")
OUT = A13 / "out"

MAIN_DAYS = (["2019-01-30", "2019-03-27", "2019-05-30", "2019-07-30", "2019-08-30", "2019-10-18", "2019-10-30",
              "2019-12-30", "2020-01-30", "2021-07-13", "2021-08-13", "2025-11-28", "2025-12-08", "2025-12-09",
              "2025-12-10", "2025-12-11", "2025-12-12", "2026-05-15", "2026-05-18", "2026-06-12"])   # configs/base.yaml
TEST = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12"]
OOT = ["2026-05-15", "2026-05-18", "2026-06-12"]
CHIX = ["2020-09-15", "2020-09-16", "2020-09-17", "2020-09-18", "2020-09-21", "2020-09-22", "2020-09-23",
        "2020-09-24", "2020-09-25", "2020-09-28", "2020-09-29", "2020-09-30"]
DAYS = {"main": MAIN_DAYS, "iex": ["2025-12-01", "2025-12-03", "2025-12-04", "2025-12-05"] + TEST + OOT,
        "ho40": TEST + OOT,
        "chix": ["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03", "2020-09-04", "2020-09-08", "2020-09-09",
                 "2020-09-10", "2020-09-11", "2020-09-14"] + CHIX,
        "lob12": ["2012-06-21"]}                                                  # scripts/v2_market.py MARKETS
MARKET = {"rp_test": "main", "rp_oot": "main", "rp_heldout_test": "main", "rp_heldout_oot": "main",
          "rp_untouched_test": "main", "rp_untouched_oot": "main", "rp_ho40_test": "ho40", "rp_ho40_oot": "ho40",
          "rp_iex_test": "iex", "rp_iex_oot": "iex", "rp_chix_test": "chix", "rp_lob12": "lob12"}
STRATA = {"test": TEST, "oot": OOT, "chix": CHIX, "lob12": ["2012-06-21"]}
SETS = [("test", ["rp_test"]), ("oot", ["rp_oot"]), ("heldout", ["rp_heldout_test", "rp_heldout_oot"]),
        ("untouched_test", ["rp_untouched_test"]), ("untouched_oot", ["rp_untouched_oot"]),
        ("ho40_test", ["rp_ho40_test"]), ("ho40_oot", ["rp_ho40_oot"]), ("iex_test", ["rp_iex_test"]),
        ("iex_oot", ["rp_iex_oot"]), ("chix", ["rp_chix_test"]), ("lob12", ["rp_lob12"])]
BRACE19 = ["stack", "stack_dr", "brace", "brace_lik", "brace_know", "brace_mean", "brace_es", "rambo", "a3", "a4",
           "a4_es", "mopo", "ppo_es", "ppo_cma", "ppo_cem", "ppo_ga", "ppo_ars", "ppo_snes", "ens_ppo_cma"]
STANDARD = ["ac_cal", "ac_lo", "ac_lo_imb", "ac_budget", "twap", "twap_l1", "vwap", "best_expert", "pov", "cj", "imb",
            "ow", "a9_kl", "a9_amb"]


def method_of(run: str) -> str:
    """'run:stack@qr_s3' / 'stack@qr_s3' -> 'stack@qr'; schedules ('ac:4') are their own method."""
    r = run.split(":", 1)[1] if run.startswith(("run:", "trun:")) else run
    return r.rsplit("_s", 1)[0] if "@" in r else run


def episode_days(comp: str, B: int = 2048, win_dir: Path = WIN) -> np.ndarray:
    z = np.load(win_dir / f"{comp}_{B}.npz")
    idx = z["meta"][:, 0].astype(int)
    dl = DAYS[MARKET[comp]] if comp in MARKET else None
    return np.array([dl[i] for i in idx]) if dl is not None else idx.astype(str)


def load_runs(comp: str, names: list, src: Path, col="is_hs") -> dict:
    """{name: (costs, assets)} from src/<name>.parquet (study files are named <rid>.parquet)."""
    out = {}
    for n in names:
        p = src / f"{n}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=[col, "asset"])
            out[n] = (d[col].to_numpy(np.float64), d["asset"].astype(str).to_numpy())
    return out


def day_weights(days_list: list, R: int, rng, mode="std") -> np.ndarray:
    """[R, n_days] counts: days drawn with replacement within their stratum (n_h, or n_h - 1 for 'nm1')."""
    pos = {d: i for i, d in enumerate(days_list)}
    W = np.zeros((R, len(days_list)))
    for h, ds in STRATA.items():
        ds = [d for d in ds if d in pos]
        if not ds:
            continue
        if len(ds) == 1:
            W[:, pos[ds[0]]] = 1.0
            continue
        k = len(ds) - 1 if mode == "nm1" else len(ds)
        draw = rng.integers(0, len(ds), size=(R, k))
        for j, d in enumerate(ds):
            W[:, pos[d]] = (draw == j).sum(1) * (len(ds) / k)
    return W


def wstats(x: np.ndarray, w: np.ndarray):
    """Weighted mean and CVaR95 for weights w [R, n] (copies of each episode): CVaR = mean of the worst
    ceil(0.05 * total weight) copies (fractional copies allowed for the n-1 rescaling)."""
    w = np.atleast_2d(w)
    tot = w.sum(1)
    mean = (w * x).sum(1) / tot
    o = np.argsort(-x)
    xs, ws = x[o], w[:, o]
    k = np.ceil(0.05 * tot - 1e-9)
    c = np.cumsum(ws, 1)
    take = np.clip(np.minimum(ws, k[:, None] - (c - ws)), 0, None)
    cvar = (take * xs).sum(1) / k
    return mean, cvar


def per_stock_cvar(x, assets, w):
    vals = []
    for a in np.unique(assets):
        m = assets == a
        vals.append(wstats(x[m], w[:, m])[1])
    return np.mean(vals, 0)


class ReplayBoot:
    """Per run and replay set (held-out pooled), the mean, CVaR95 and per-stock CVaR95 under R day resamples
    (replicate 0 = the point estimate, all weights 1)."""

    def __init__(self, R=4000, seed=20261127, mode="std", col="is_hs"):
        self.R, self.mode, self.col = R, mode, col
        self.rng = np.random.default_rng(seed)
        self.alldays = sorted({d for c in MARKET for d in episode_days(c)})
        self.W = np.vstack([np.ones((1, len(self.alldays))), day_weights(self.alldays, R, self.rng, mode)])
        self.dpos = {d: i for i, d in enumerate(self.alldays)}
        self._ep = {}

    def ep_w(self, comps):
        key = tuple(comps)
        if key not in self._ep:
            di = np.concatenate([[self.dpos[d] for d in episode_days(c)] for c in comps])
            self._ep[key] = self.W[:, di]
        return self._ep[key]

    def run_stats(self, comps, run_files: list, per_stock=False):
        """run_files: one parquet path per component (pooled in order). Returns dict of [R+1] arrays."""
        xs, aa = [], []
        for p in run_files:
            d = pd.read_parquet(p, columns=[self.col, "asset"])
            xs.append(d[self.col].to_numpy(np.float64))
            aa.append(d["asset"].astype(str).to_numpy())
        x, a = np.concatenate(xs), np.concatenate(aa)
        w = self.ep_w(comps)
        assert w.shape[1] == len(x), (comps, w.shape, len(x))
        m, c = wstats(x, w)
        out = {"mean": m, "cvar": c}
        if per_stock:
            out["cvar_stock"] = per_stock_cvar(x, a, w)
        return out


def seed_combine(per_run: dict, methods: dict, R: int, rng) -> dict:
    """per_run[run] = [R+1] array; methods[m] = list of its runs. Seeds resampled with replacement per replicate
    (replicate 0: every seed once). Returns {method: [R+1]}."""
    out = {}
    for m, runs in methods.items():
        A = np.stack([per_run[r] for r in runs])            # [n_seeds, R+1]
        n = len(runs)
        if n == 1:
            out[m] = A[0]
            continue
        draw = rng.integers(0, n, size=(R, n))
        boot = A[draw, np.arange(1, R + 1)[:, None]].mean(1)
        out[m] = np.concatenate([[A[:, 0].mean()], boot])
    return out


def frontier_D(pm, pc, sm, sc):
    """Risk-matched cost difference of a policy (mean pm, CVaR pc) against schedules (means sm, CVaRs sc, arrays):
    efficient schedule points (not dominated), sorted by CVaR, linear interpolation of the mean at pc.
    Returns (D, reachable); if pc < smallest efficient CVaR, D is taken at that endpoint and reachable is False."""
    sm, sc = np.asarray(sm, float), np.asarray(sc, float)
    eff = [i for i in range(len(sm)) if not np.any((sm <= sm[i]) & (sc <= sc[i]) & ((sm < sm[i]) | (sc < sc[i])))]
    o = sorted(eff, key=lambda i: sc[i])
    xc, ym = sc[o], sm[o]
    if pc < xc[0]:
        return pm - ym[0], False
    if pc >= xc[-1]:
        return pm - ym[-1], True
    j = np.searchsorted(xc, pc) - 1
    f = (pc - xc[j]) / (xc[j + 1] - xc[j])
    return pm - (ym[j] + f * (ym[j + 1] - ym[j])), True


def interval(a, lo=2.5, hi=97.5):
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]
