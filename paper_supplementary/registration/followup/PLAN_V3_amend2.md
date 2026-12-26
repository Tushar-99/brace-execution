# PLAN_V3 amendment 2 (2026-12-02): W3b, BRACE trained on the VWAP-relative cost

Written before any W3b training. Code (branch v3, uncommitted; snapshot in provenance/): brace.sim.core accumulates
the background market trades (volume, cash at the first non-empty level's price, pre-event reference) of every episode;
brace.sim.env, only with BRACE_V3_OBJECTIVE=vwap, charges the episode cost against the interval VWAP of those trades at
the last decision (arrival cost - (p0 - VWAP), coarse ticks). Checks done before this amendment (CPU, 64 seeded
episodes, TWAP): with the switch off the v3 code reproduces the v2 code bit for bit; with it on the charge equals the
analytic term (max |difference| 1.9e-6 hs).

Training: arm `vwap` = stack / qr / tag vwap, 10 seeds (0-9), v2 config, prior and kappa range. Stated limitation: the
CVaR budget input is on the arrival-cost scale (14.9-22.3 hs) while VWAP-relative costs are an order of magnitude
smaller, so the CVaR constraint is not expected to bind: the arm learns mean VWAP tracking.

- **T12 (fresh days, registered replay, interval-VWAP benchmark of W3a)**: VWAP-BRACE (10 seeds) CVaR95 below TWAP's.
  Day-clustered paired bootstrap (10,000 resamples, seed 20261205), one-sided alpha 0.05, a family of its own.
Reported beside it: mean VWAP cost; arrival-cost levels of the same policies (the expected price of VWAP tracking).
