# PLAN_V3 amendment 1 (2026-12-02): the adversary on untouched data (W2, phase 1)

Written before any U25 evaluation of the policies below. PLAN_V3.md is unchanged.

The v2 study's exact adversary isolation is adversarial BRACE (`brace@qrr`, 5 seeds) against its twin trained on the
same simulator without the adversary (`stack@qrr`, 5 seeds). It was never evaluated on the 97 untouched IEX days of
2025 (U25, review_A13 roots/u25, windows rp_u25_4096 and the mirrored rp_u25_buy_4096, 4,096 orders each).

- **T5 (selling, U25)**: adversarial BRACE CVaR95 below its no-adversary twin.
- **T6 (buying, U25)**: the same.

Registered replay rule, kappa = k_ref of the U25 root, review_A13 harness. Paired day-clustered bootstrap over the
97 days (10,000 resamples, seed 20261203), one-sided alpha 0.05, Holm over T5-T6 (a family of its own: the adversary
question). Reported beside them: mean costs, TWAP and BRACE levels from review_A13 out/W2U, and the same comparison on
the fresh days (rp_fresh, real deep book h = 0, W1) as descriptive.
