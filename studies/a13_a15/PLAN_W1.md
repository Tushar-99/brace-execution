# PLAN W1: where on the fresh days does BRACE gain? (post hoc, descriptive)

Written 2026-11-29, after all fresh-day results were seen, and before this analysis was computed. Hashed in
`PLAN_W1.sha256` before it runs. Status: **post hoc, descriptive**. Nothing here is confirmatory, and no p-value is
used as a test.

## Data

- Confirmatory fresh-day set `rp_fresh` (4,096 sell orders, 107 IEX days, registered replay rule), episode files of
  the kappa_ref re-run (`out_k18/E5/rp_fresh`, identical to `out/X1/rp_fresh`).
- Methods:
  - TWAP;
  - plain BRACE (`stack@qr`, all 10 seeds, as in the confirmatory test C1);
  - BRACE + SNES (`ppo_snes@qr`, 5 seeds);
  - the AC grid (12 urgencies);
  - KL-robust AC (`a9_kl`) and calibrated AC (`ac_cal`), the two classical schedules fixed in advance on training
    data.

## Market conditions (exogenous: the replay has no persistent impact, so the price path does not depend on the policy)

Per order, over its execution interval (20 s, 20 s + T]:

- **Adverse move** A = -(p_last - p_0), with prices in coarse ticks, converted to half-spreads (x 2). A > 0 means
  that the price fell during the order, which is bad for a seller.
- **Realised volatility** V = sqrt(sum of squared changes of p) over the events in the interval.

Strata are the quintiles of A and the terciles of V over all 4,096 orders. The cut points are fixed on the sample.

## Statistics (two-way bootstrap, days x seeds, R = 2,000, generator 20261129)

1. For each stratum: mean cost of each method, and method minus TWAP with a 95% interval.
2. Quantile profile: the cost quantiles q50, q75, q90, q95 and q99 of each method, minus TWAP's.
3. Tail rank: BRACE + SNES CVaR95 minus the lowest CVaR95 on the AC grid, with the minimum taken in each replicate.
   Also BRACE + SNES minus KL-robust AC, for CVaR95 and for the mean.

## Reporting

All strata and all methods are reported, including the strata in which BRACE costs more than TWAP. Everything from
this plan is labelled post hoc in the paper.
