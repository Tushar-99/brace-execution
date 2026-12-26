# PLAN_V3 amendment 4 (2026-12-02): L9 equal training budget; decision rules for W1c and W5 retraining

Written before any L9 training and before any W1 (real deep book) or W5 (30/60-minute) result was seen. PLAN_V3.md
and amendments 1-3 are unchanged.

## L9: BRACE trained with the compute of BRACE + SNES

In v2, BRACE (`stack@qr`) trains with PPO for 20 iterations of 1,024 simulated orders (20,480 orders). BRACE + SNES
(`ppo_snes@qr`) starts from that policy and adds 200,000 SNES orders on the plain QR simulator (pop 32, 6,144 orders
per generation; its snapshot scoring on the validation simulator is not counted here). The comparison of the two is
therefore confounded by a ~10x difference in training orders.

- Arm `eqb` = stack / qr / tag eqb, PPO for 215 iterations (220,160 orders, the 220,480 of BRACE + SNES rounded down to
  whole iterations), everything else as v2 (config, prior, kappa range, entropy annealed over the run as in v2),
  seeds 0-9, DGX root_main (v2 prior, k_ref 18.58). Code: train_v3.py ARMS["eqb"] (branch v3, snapshot in
  provenance/).
- Evaluation: CPU replay on the fresh IEX days (rp_fresh, registered replay, 4,096 orders, kappa 18.58; review_A13
  harness), and on the real 10-level book at h = 0 (W1, descriptive).
- **T14 (fresh days, registered replay)**: BRACE + SNES (5 seeds) CVaR95 below equal-budget BRACE (10 seeds).
  Day-clustered paired bootstrap over the 107 days (10,000 resamples, seed 20261206), one-sided alpha 0.05, a family
  of its own. Supported: SNES's tail gain is not explained by its extra simulator orders alone. Not supported: the gain
  is within what the same compute spent on PPO gives.
- Reported beside it: mean and CVaR95 of equal-budget BRACE, BRACE (20 iterations, 10 seeds), BRACE + SNES and TWAP,
  levels side by side; the training curves of the eqb runs.

## W1c (deep-book-aware simulator and retraining): decision rule

W1c needs a K = 10 queue-reactive calibration of the training simulator and retraining; it is not run in this round.
Rule fixed now: if T1 (BRACE CVaR95 below TWAP on the real deep book, h = 0) is supported, the deep-book limitation is
answered by evaluation and W1c is listed as future work; if T1 is not supported, W1c becomes the first item of the
next round with its own plan. The same rule applies to W5 retraining for long horizons: it is planned only if BRACE's
CVaR95 at 30 or 60 minutes is above TWAP's (descriptive W5 levels).
