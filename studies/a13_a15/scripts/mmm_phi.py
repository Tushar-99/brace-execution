"""Min, Moallemi & Maglaras (2022) CVaR-optimal execution: phi(q) solving the Emden-Fowler problem
phi^2 phi'' = -q on (0,1), phi(0) = phi(1) = 0, phi > 0 (their eq. 30), via the parametric Bessel solution (eqs. 31-35)
with the constants a, b fixed numerically (the preprint's eq. 32 is internally inconsistent), checked against the ODE
residual and against the paper's Table 1 (theoretical CVaR of the dynamic policy).

  python mmm_phi.py   -> mmm_phi.npz (q grid, phi), prints the checks
"""
import numpy as np
from scipy import optimize, special
from scipy.stats import norm

J, Y, K = special.jv, special.yv, special.kv
nu = 1.0 / 3


def ZL(t): return -2 / np.pi * K(nu, t)
def ZR(t): return np.sqrt(3) * J(nu, t) - Y(nu, t)
def d(f, t, h=1e-6): return (f(t + h) - f(t - h)) / (2 * h)


tbar = optimize.brentq(ZR, 1.0, 3.0)
def curves(a, b):
    tl = np.concatenate([np.geomspace(1e-4, 1, 3000), np.linspace(1, 30, 6000)[1:]])
    tr = np.linspace(1e-4, tbar - 1e-7, 8000)
    qL = a * tl ** (-2 / 3) * ((tl * d(ZL, tl) + ZL(tl) / 3) ** 2 - tl ** 2 * ZL(tl) ** 2)
    pL = b * tl ** (2 / 3) * ZL(tl) ** 2
    qR = a * tr ** (-2 / 3) * ((tr * d(ZR, tr) + ZR(tr) / 3) ** 2 + tr ** 2 * ZR(tr) ** 2)
    pR = b * tr ** (2 / 3) * ZR(tr) ** 2
    q, p = np.concatenate([qL, qR]), np.concatenate([pL, pR])
    o = np.argsort(q)
    return q[o], p[o]


a = 1.0 / (tbar ** (4 / 3) * d(ZR, tbar) ** 2)
best = None
for name, b in (("b = a (9/2)^(1/3)", a * 4.5 ** (1 / 3)), ("b = a (2/9)^(1/3)", a * (2 / 9) ** (1 / 3))):
    q, p = curves(a, b)
    g = np.linspace(0.02, 0.98, 400)
    ph = np.interp(g, q, p)
    h = g[1] - g[0]
    res = ph[1:-1] ** 2 * (ph[2:] - 2 * ph[1:-1] + ph[:-2]) / h ** 2 + g[1:-1]
    err = float(np.abs(res).max())
    print(f"{name}: a={a:.4f} b={b:.4f} q-range [{q.min():.4f}, {q.max():.4f}] max ODE residual {err:.2e}")
    if best is None or err < best[0]:
        best = (err, name, q, p, b)
err, name, q, p, b = best
print("using", name)
# Table 1 check: theoretical CVaR of the dynamic policy = V(x,q)/q with V = (3/4)^(2/3) sigma^(2/3) eta^(1/3) x^(4/3) phi(q)
sigma, eta = 5.06, 1.56e3
for qq, paper in ((0.1, 44.96), (0.2, 38.26), (0.5, 25.48), (0.8, 13.92), (0.9, 9.03)):
    V = 0.75 ** (2 / 3) * sigma ** (2 / 3) * eta ** (1 / 3) * np.interp(qq, q, p)
    print(f"q={qq}: CVaR theory {V / qq:.2f} (paper {paper})")
grid = np.linspace(0, 1, 20001)
phi = np.interp(grid, np.concatenate([[0], q, [1]]), np.concatenate([[0], p, [0]]))
np.savez("mmm_phi.npz", q=grid, phi=phi)
kap = norm.pdf(norm.ppf(0.95))
print(f"phi(0.05)={np.interp(0.05, grid, phi):.5f}  kappa(0.05)={kap:.5f}")
