"""CVaR constraint machinery (Rockafellar & Uryasev 2000; Chow et al. 2018; Stooke et al. 2020).

  L(theta, nu, lambda) = E[C] + lambda(kappa) ( nu(kappa) + E[(C - nu)^+]/(1 - alpha) - kappa )

lambda(kappa) and nu(kappa) are piecewise-linear functions of kappa on a bin grid (multiplier as a
function of kappa, PDF 4.1). nu tracks VaR_alpha within each bin (exact minimiser of the RU
objective for the current policy); lambda follows PI dual ascent on the estimated constraint
violation (the controller has P, I and D gains; the study's config sets k_d = 0, so it acts as a PI update). The policy state is augmented with accrued cost c_k and nu (time-consistency).
"""
from __future__ import annotations

import numpy as np
import torch


def cvar(x: np.ndarray, alpha: float) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) == 0:
        return float("nan")
    k = int(np.floor(alpha * len(x)))
    return float(x[k:].mean())


def var(x: np.ndarray, alpha: float) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), alpha))


class KappaDual:
    def __init__(self, k_lo: float, k_hi: float, n_bins: int, alpha: float, kp=0.05, ki=0.01, kd=0.0,
                 lam0: float = 0.0, ema: float = 0.5, enabled: bool = True):
        self.centers = np.linspace(k_lo, k_hi, n_bins) if n_bins > 1 else np.array([0.5 * (k_lo + k_hi)])
        self.alpha, self.kp, self.ki, self.kd, self.ema = alpha, kp, ki, kd, ema
        self.lam = np.full(len(self.centers), lam0)
        self.nu = np.full(len(self.centers), np.nan)
        self.integ = np.zeros(len(self.centers))
        self.prev = np.zeros(len(self.centers))
        self.enabled = enabled
        self.hist = []

    def _interp(self, arr, kappa):
        k = np.asarray(kappa, dtype=float)
        if len(self.centers) == 1:
            return np.full_like(k, arr[0])
        return np.interp(k, self.centers, arr)

    def lam_of(self, kappa):
        if not self.enabled:
            return np.zeros_like(np.asarray(kappa, dtype=float))
        return self._interp(self.lam, kappa)

    def nu_of(self, kappa):
        nu = np.where(np.isnan(self.nu), np.nanmean(self.nu) if np.isfinite(self.nu).any() else 0.0, self.nu)
        return self._interp(nu, kappa)

    def assign(self, kappa):
        k = np.asarray(kappa, dtype=float)
        return np.abs(k[:, None] - self.centers[None, :]).argmin(1)

    def update(self, kappa: np.ndarray, cost: np.ndarray) -> dict:
        b = self.assign(kappa)
        out = {}
        for i in range(len(self.centers)):
            m = b == i
            if m.sum() < 20:
                continue
            c = cost[m]
            v = var(c, self.alpha)
            self.nu[i] = v if np.isnan(self.nu[i]) else self.ema * self.nu[i] + (1 - self.ema) * v
            ru = self.nu[i] + np.maximum(c - self.nu[i], 0).mean() / (1 - self.alpha)
            err = ru - kappa[m].mean()
            self.integ[i] = np.clip(self.integ[i] + err, -50, 200)
            d = err - self.prev[i]
            self.prev[i] = err
            if self.enabled:
                self.lam[i] = max(0.0, self.kp * err + self.ki * self.integ[i] + self.kd * d)
            out[i] = {"cvar_est": float(cvar(c, self.alpha)), "kappa": float(kappa[m].mean()), "lam": float(self.lam[i]),
                      "nu": float(self.nu[i]), "n": int(m.sum())}
        self.hist.append(out)
        return out

    def state_dict(self):
        return {k: getattr(self, k).tolist() if isinstance(getattr(self, k), np.ndarray) else getattr(self, k)
                for k in ("centers", "lam", "nu", "integ", "prev", "alpha", "kp", "ki", "kd", "ema", "enabled")}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, np.array(v) if isinstance(v, list) else v)
