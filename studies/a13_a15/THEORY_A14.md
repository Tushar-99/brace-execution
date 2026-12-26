# A14 F6: why adversarial robustness acts as urgency in optimal execution (derivation)

Status: a derivation written for the review on 2026-11-28, checked numerically (`scripts/theory_check.py`,
`out/F6_theory_check.json`). It has not been peer-reviewed. The co-authors should check each step, and the
bibliographic details, before the paper relies on it.

## Setting
Sell X shares over N periods of length tau. The policy may be adaptive. The model is Almgren-Chriss (AC):
- the price is Bachelier with volatility sigma;
- temporary impact is linear with coefficient eta;
- permanent impact is linear; it adds a constant to the cost and is dropped.

For a deterministic schedule with holdings x_0 = X, x_1, ..., x_N = 0 and trades n_k = x_{k-1} - x_k, the implementation
shortfall C is Gaussian with

- A(x) = E[C] = (eta / tau) sum_k n_k^2
- V(x) = Var[C] = sigma^2 tau sum_{k=1}^{N-1} x_k^2.

An adversary chooses the law Q of the price noise after seeing the policy, within a relative-entropy budget
KL(Q || P) <= eps. The robust cost of a policy pi is J_eps(pi) = sup_{KL(Q||P) <= eps} E_Q[C^pi].

## Step 1: the robust cost is a risk-sensitive cost (Donsker-Varadhan duality)
For C with finite exponential moments,

  sup_{KL(Q||P) <= eps} E_Q[C] = inf_{theta > 0} { theta log E_P[exp(C / theta)] + theta eps }.

This is the duality behind robust control with relative-entropy constraints (Petersen, James & Dupuis 2000; Hansen &
Sargent 2008). For a fixed theta, the bracket is the certainty equivalent of a CARA (exponential-utility) agent with risk
aversion 1/theta.

## Step 2: the robust optimum is a deterministic schedule
Both minimisations are infima, so they can be exchanged:

  min_pi J_eps(pi) = inf_theta min_pi { theta log E exp(C^pi / theta) } + theta eps.

For each fixed theta, the inner problem is optimal execution for a CARA agent. In the AC model with Bachelier prices,
the optimal adaptive strategy for a CARA agent is deterministic (Schied, Schoeneborn & Tehranchi 2010, under their
assumptions). The minimum over adaptive policies therefore equals the minimum over deterministic schedules, for every
theta and so for the robust problem.

## Step 3: the robust schedule is an AC schedule with higher urgency
For a deterministic schedule C is Gaussian, so theta log E exp(C / theta) = A + V / (2 theta). The infimum over theta
is attained at theta* = sqrt(V / (2 eps)), which gives

  J_eps(x) = A(x) + sqrt(2 eps V(x)).

A schedule off the (V, A) efficient frontier is dominated, so the minimiser lies on the frontier. That is the family of
mean-variance AC schedules. Along the frontier dA/dV = -lambda, the mean-variance multiplier. The first-order condition
is therefore

  lambda(eps) = sqrt(2 eps) / (2 sqrt(V(x*(eps)))).

As eps rises, the optimal V falls: the penalty sqrt(V) is increasing in V, so the objective has increasing differences.
Hence lambda(eps) rises, and so does the AC urgency kappa T (kappa^2 = lambda sigma^2 / eta). In particular:
- eps -> 0 gives TWAP;
- a large eps gives immediate liquidation.

Numerical check (N = 10, sigma = 1, eta = 0.05):

| eps | kappa T |
|---|---|
| 0 | 0 |
| 0.01 | 1.80 |
| 0.1 | 3.91 |
| 0.5 | 7.51 |
| 2.13 | 16.1 |
| 4 | 29.0 |

At eps = 8 the schedule sells at once. In every case the minimiser of J_eps matches the AC schedule at lambda(eps) to
within 1e-7.

**Proposition.** In the AC model with Bachelier prices and linear temporary impact, the KL-robust optimal execution
policy is a deterministic AC schedule. Its urgency kappa T is non-decreasing in the adversary's budget eps, from TWAP
(eps = 0) to immediate liquidation. A CVaR_alpha objective selects a point on the same frontier: for a Gaussian cost,
CVaR_alpha = A + k_alpha sqrt(V) with k_alpha = phi(Phi^{-1}(alpha)) / (1 - alpha), which equals J at
eps = k_alpha^2 / 2 (2.13 for alpha = 0.95; Monte Carlo check: 0.5661 against 0.5656). So in this model robustness, CVaR
and mean-variance aversion are one control, urgency.

**Corollary.** In the AC model, no adaptive policy, adversarially trained or not, can do better on the robust objective
than an AC schedule of the right urgency.

## Step 4: the BRACE adversary, to first order (heuristic)
The BRACE adversary is not a full KL ball. It moves a finite set of rate parameters phi, and the plausibility of a move
is enforced by a likelihood penalty. For small moves:
- the likelihood loss is approximately (1/2) phi' I phi, with I the Fisher information;
- the worst-case expected cost under budget eps is, to first order, A + sqrt(2 eps) sigma_proj(pi).

Here sigma_proj(pi)^2 = g' I^{-1} g, with g = Cov_P(C^pi, score). It is the variance of the cost explained by the
directions the adversary can move. Small-ball expansions of this kind are standard in robust sensitivity analysis
(e.g. Lam 2016).

So the adversary penalises the part of the cost spread that its directions can move. When that part grows with the time
inventory is held, as with event rates that drive price moves and fills, the robust policy trades faster.

This step is a heuristic. In the study:
- the adversary is penalty-constrained, not hard-constrained;
- its gradients are score-function estimates;
- the policy class is a neural policy, not a schedule.

## How this connects to the evidence
These are the paper's empirical tests of the corollary outside the AC model:
- **Urgency.** The adversary changes the policy's urgency: kappa T_eff 1.6 for `brace` against about 0 for `stack@qrr`,
  and it lowers the tail at a higher mean cost (E3). This is the direction of the Proposition.
- **The AC frontier dominates.** The learned policies lie on or above it on recorded flow (E1) and on fresh days (E5 C2).
- **Little adaptive gain.**
  - Their tail gains are almost entirely reproduced by deterministic schedules along their own mean path (E2).
  - The Corollary predicts that only effects outside the AC model (queue position, fills, depth) can give an adaptive
    gain. A14 F3 tests the one candidate, BRACE + SNES.

Related observation: Spooner & Savani (2020) report that adversarial training in market making yields risk-averse
behaviour. The Proposition gives an exact version of this for execution in the AC model.

## References (verify details before submission)
- Almgren, R. & Chriss, N. (2001). Optimal execution of portfolio transactions. Journal of Risk 3(2).
- Petersen, I. R., James, M. R. & Dupuis, P. (2000). Minimax optimal control of stochastic uncertain systems with
  relative entropy constraints. IEEE Transactions on Automatic Control 45(3).
- Hansen, L. P. & Sargent, T. J. (2008). Robustness. Princeton University Press.
- Schied, A., Schoeneborn, T. & Tehranchi, M. (2010). Optimal basket liquidation for CARA investors is deterministic.
  Applied Mathematical Finance 17(6).
- Lam, H. (2016). Robust sensitivity analysis for stochastic systems. Mathematics of Operations Research 41(4).
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. Journal of Risk 2(3).
- Spooner, T. & Savani, R. (2020). Robust market making via adversarial reinforcement learning. IJCAI.
