"""A14 F6: numerical check of the theory note (THEORY_A14.md) in the discrete Almgren-Chriss model.

Sell X = 1 over N = 10 periods (tau = T/N, T = 1); linear temporary impact eta, Bachelier price with volatility sigma.
For a deterministic schedule x_0 = X > x_1 > ... > x_N = 0 (holdings), cost C ~ Normal(A, V) with
    A(x) = (eta / tau) * sum n_k^2,   V(x) = sigma^2 * tau * sum_{k=1}^{N-1} x_k^2,   n_k = x_{k-1} - x_k.
KL-robust cost with budget eps: J_eps(x) = A(x) + sqrt(2 eps V(x)) (Donsker-Varadhan, Gaussian).
Checks: (1) the minimiser of J_eps equals the mean-variance AC schedule with lambda = sqrt(2 eps) / (2 sqrt(V*));
(2) its urgency kappa*T rises with eps; (3) CVaR95 of C is J at eps = k^2 / 2, k = phi(z_.95) / 0.05.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))

N, T, X, SIGMA, ETA = 10, 1.0, 1.0, 1.0, 0.05
TAU = T / N


def AV(inner):
    x = np.concatenate([[X], inner, [0.0]])
    n = -np.diff(x)
    return (ETA / TAU) * (n ** 2).sum(), SIGMA ** 2 * TAU * (inner ** 2).sum()


def mv_schedule(lam):
    """Exact discrete AC mean-variance optimum: x_k = X sinh(kt (N - k)) / sinh(kt N), cosh(kt) = 1 + lam s^2 tau^2/(2 eta)."""
    kt = np.arccosh(1 + lam * SIGMA ** 2 * TAU ** 2 / (2 * ETA)) if lam > 0 else 0.0
    k = np.arange(1, N)
    if kt == 0:
        return X * (N - k) / N, 0.0
    return X * np.sinh(kt * (N - k)) / np.sinh(kt * N), kt * N      # kt per period * N periods = kappa * T


def robust_schedule(eps):
    f = lambda z: AV(z)[0] + np.sqrt(2 * eps * AV(z)[1])  # noqa: E731
    z0 = mv_schedule(1.0)[0]
    r = minimize(f, z0, method="L-BFGS-B", bounds=[(0, X)] * (N - 1), options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 10000})
    return r.x


def main():
    k95 = norm.pdf(norm.ppf(0.95)) / 0.05
    rows = []
    for eps in [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, k95 ** 2 / 2, 4.0, 8.0]:
        z = robust_schedule(eps)
        A, V = AV(z)
        lam = np.sqrt(2 * eps) / (2 * np.sqrt(V)) if eps > 0 else 0.0
        zmv, kT = mv_schedule(lam)
        rows.append({"eps": round(eps, 4), "kappaT": round(float(kT), 4), "lambda": round(float(lam), 5),
                     "mean_A": round(float(A), 5), "std": round(float(np.sqrt(V)), 5),
                     "robust_cost": round(float(A + np.sqrt(2 * eps * V)), 5),
                     "max_abs_diff_to_MV_schedule": float(np.abs(z - zmv).max()),
                     "front_holding_x1": round(float(z[0]), 4)})
    # CVaR95 of the Gaussian cost equals the KL-robust cost at eps = k95^2 / 2 for any fixed schedule
    z = mv_schedule(2.0)[0]
    A, V = AV(z)
    x = np.random.default_rng(0).normal(A, np.sqrt(V), 2_000_000)
    q = np.quantile(x, 0.95)
    res = {"setup": {"N": N, "T": T, "X": X, "sigma": SIGMA, "eta": ETA}, "k95": k95, "eps_cvar95": k95 ** 2 / 2,
           "rows": rows, "cvar95_check": {"monte_carlo": float(x[x >= q].mean()), "A_plus_k95_std": float(A + k95 * np.sqrt(V))},
           "kappaT_nondecreasing_in_eps": bool(all(rows[i + 1]["kappaT"] >= rows[i]["kappaT"] - 1e-9 for i in range(len(rows) - 1)))}
    out = Path(__file__).resolve().parents[1] / "out" / "F6_theory_check.json"
    out.write_text(json.dumps(res, indent=1))
    for r in rows:
        print(r)
    print("CVaR95 check", res["cvar95_check"], "monotone", res["kappaT_nondecreasing_in_eps"])


if __name__ == "__main__":
    main()
