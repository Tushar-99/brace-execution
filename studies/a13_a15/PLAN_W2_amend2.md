# PLAN W2, amendment 2: the Min-Moallemi-Maglaras CVaR-optimal dynamic policy as a strong baseline

Written 2026-11-29, at the user's request, before any stage-1 result of PLAN_W2.md or amendment 1 was read. Hashed in
`PLAN_W2_amend2.sha256` before any stage-1 output is read. The selection rule is unchanged, because MMM is a
baseline and not a candidate.

## The policy (Min, Moallemi & Maglaras 2022, arXiv 2201.11962)

The source is the continuous-time, infinite-horizon Almgren-Chriss model with quadratic temporary impact (eta/2) and
the CVaR level q. The optimal dynamic CVaR policy has the following parts.

- **Trading rate:** `pi = (4/3)^(1/3) sigma^(2/3) eta^(-2/3) X^(1/3) phi(Q)/Q` (their eq. 36).
- **Quantile state:**
  - `dQ = g dW`, with `g = -(4/3)^(2/3) sigma^(1/3) eta^(-1/3) X^(-1/3) phi(Q)^2/Q` (eq. 37), starting from Q_0 = q.
  - Q is clipped to [1e-5, 1 - 1e-5], as in their simulation.
- **phi:** solves `phi^2 phi'' = -q`, with `phi(0) = phi(1) = 0`. It is taken from their parametric Bessel solution,
  with the constants fixed numerically: a = 0.2910 and b = a (2/9)^(1/3) = 0.1763 (the preprint's printed relation
  b = a (9/2)^(1/3) does not solve the ODE). `scripts/mmm_phi.py` reproduces the paper's Table 1 theoretical CVaR
  values to within 0.03 bp.
- **Static CVaR-optimal counterpart:** the exponential schedule X_t = e^(-t/tau*), with
  `tau* = (eta x q / (sqrt2 sigma kappa(q)))^(2/3)` (eq. 47), where `kappa(q) = phi_N(Phi^-1(1-q))`.

## Adaptation to the replay task (fixed before any result)

- **Units:**
  - time is measured in units of the order's horizon T, with decisions every 1/N;
  - price moves are measured in units of the horizon's volatility: `W` is the observation `(pref - p0)/(sig_epoch sqrt N)`
    (feature 3, already used by the study's policies);
  - inventory is the fraction of the order held; sigma = 1.
- **CVaR level:** q = 0.05, matching CVaR95.
- **Impact scale:** the model has one free scale. eta is set so that the static optimal schedule has the time constant
  tau* = T / kT, with kT in {1, 2, 3, 4, 6, 8}. This gives the family `mmm:<kT>`, indexed like the AC urgency grid;
  `eta = sqrt2 kappa(q) (1/kT)^(3/2) / q`.
- **Discretisation:**
  - at each decision, Q is updated with the price move over the last interval, using X at the start of that interval;
  - the child order is `min(pi * (1/N), X)` times the order size, sent as a market order on the study's action grid;
  - the forced final order sells what remains, as for every policy.
- **Static counterpart:** `mmmexp:<kT>`, the exponential schedule `X_k = exp(-k kT / N)` for k < N, sold by continuous
  market orders (as the continuous-order AC schedules), with the forced final order selling what remains.
- **Sides:** the seller convention is applied on price-mirrored windows for buying, as for every policy.

## Where it is evaluated

- On the 11 development sets (stage 1, as a reported baseline).
- On U25, sell and buy (as a strong baseline in the secondary comparisons of amendment 1: V* minus the best `mmm`
  point at V*'s tail, in mean and in CVaR95).
- The whole MMM family is also reported, together with its own frontier.
