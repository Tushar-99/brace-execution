# PLAN X1-SIDE: does the effect differ between buying and selling? (post hoc)

Written 2026-11-29, **after** the X1 results were seen, and before this test was computed. Hashed in
`PLAN_X1_SIDE.sha256` before its jobs are submitted. Status: **post hoc** (internal, single-author, not co-signed).
The hash fixes the test and its reading rule before the test's result exists. It does not make the test
pre-specified with respect to the X1 data.

## Question

X1 reports each contrast separately on the sell and the buy side (e.g. C1: -3.44 selling, -4.44 buying, 3-6 min).
Separate significance on each side does not show that the two sides agree. This plan tests the difference directly.

## Contrasts

For each buy/sell pair of X1 cells, on identical episodes (the buy cell is the mirror of the sell cell's windows):

- **I1 (primary):** [plain BRACE - TWAP, CVaR95]_buy - [plain BRACE - TWAP, CVaR95]_sell
- I2: the same for the mean cost
- I3: [BRACE + SNES - cloneG, CVaR95]_buy - [same]_sell
- I4: [adversary - twin, CVaR95]_buy - [same]_sell

Pairs: (rp_fresh, rp_fresh_buy), (rp_fresh_large, rp_fresh_buy_large), (rp_fresh_long, rp_fresh_long_buy),
(rp_fresh_long_large, rp_fresh_long_buy_large), (rp_crypto, rp_crypto_buy).

Rules: registered replay for all five pairs (primary); deep book (h = 0) for the three pairs that have it
(secondary).

Units: half-spreads for the four equity pairs; basis points for crypto (as the paper reports crypto), with
half-spreads for crypto also reported.

## Statistics

- Same two-way bootstrap as X1: calendar days resampled, with the buy and sell cell of a pair sharing the same day
  weights (X1's family seed), and seeds resampled within method. R = 10,000. Seed generator 20261129.
- Pairing: the contrast is formed per policy seed on each side, then buy minus sell per seed, then the seeds are
  combined. Days and seeds are therefore paired across the two sides.
- Two-sided p = 2 min(share of replicates >= 0, share <= 0), capped at 1.
- Holm across the five registered pairs, separately for each of I1-I4; Holm across the three deep pairs separately.
- Check: replicate 0 of each side's contrast must equal X1's reported estimate (within 1e-3). If not, stop.

## Reading rule (fixed now)

- If no pair has a Holm-adjusted two-sided p < 0.05 for I1, the paper states that **no difference between the sides
  was detected** and gives the 95% intervals as the range of differences the data allow. It does not claim that the
  sides are equal.
- If a pair has Holm p < 0.05, the paper states which side has the larger tail gain in that pair.
- I2-I4 are reported in the same form, as secondary results. Everything from this plan is labelled post hoc.
