# PLAN v5: TWAP + SNES on a second venue (Nasdaq)

Written 21 Dec 2026 (15:03 IST), after v4c (S1-S3) and v4d (P1-P6) were known, and before any Nasdaq market root, replay
window, deep book or deep window of this plan was built, and before any policy of this plan was replayed on Nasdaq.

## Why

S1-S3 and P1-P6 were all supported on IEX: TWAP + SNES (BRACE's SNES correction on TWAP, trained on the IEX ten-level
book) lies below the AC frontier on 97 days of 2025 it never saw, also with the cheapest pricing of depth beyond the
recorded book, with slow refill and when buying. Every one of those days is from one venue, IEX, whose displayed books are
thin. This plan asks whether the same frozen policies, under the same tests, lie below the frontier on a second venue.

## Data

- Venue: Nasdaq (TotalView-ITCH 5.0 public sample days), order books rebuilt by tools/itch_to_lobster.py to ten levels
  per side (BRACE/data/itch/lobster). Nasdaq's displayed books are much deeper than IEX's.
- Stocks: the 16 of S1-S3. Meta Platforms is the main study's asset FB, read as FB before 2022-06-09 and as META from
  then on (brace.data.itch.symbol_on, the v2 data fix).
- Days: every day with books of all 16 stocks (20 days, 2019-01-30 to 2026-06-12), minus early closes: 2025-11-28
  (session ends 13:00). 19 days: 2019-01-30, 03-27, 05-30, 07-30, 08-30, 10-18, 10-30, 12-30; 2020-01-30; 2021-07-13,
  08-13; 2025-12-08, 09, 10, 11, 12; 2026-05-15, 05-18, 06-12. If a stock-day turns out unusable (no events after
  processing), that day is dropped for all stocks and the drop is reported.
- Use before this plan: these stock-days are the main study's Nasdaq data (BRACE policies were trained on the 2019-2021
  days, other methods evaluated on the rest, with the three-level replay). TWAP + SNES never saw any Nasdaq data: it was
  trained on IEX days 2025-12-15 to 2026-05-14 and selected on IEX days 2026-05-19 to 2026-06-11. No Nasdaq date falls in
  those two windows. TWAP, the AC schedules and the clones have nothing to train. So the test is out of venue for the
  overlay; for 2026-05-15, 05-18 and 06-12 it is not out of period.
- Pipeline: identical to S1-S3 (u25_build.py data/tables with itch_dir = the Nasdaq books and these days; build_win.py;
  v4c_build.py deep/win with the Nasdaq root). Market name nqv5, split oot, tables sim_params_nqv5_oot.pt (constants only;
  nothing is fitted or trained), kappa = k_ref of the study (results/prior/kappa_range.json, as S1-S3).
- Orders: three draws of 4,096 selling orders with the registered sampler: rp_nq (seed 61001), rp_nqb (61002), rp_nqc
  (61003).

## Gates (before any test is computed)

- G1, per stock: deep-book levels 1-3 equal the registered queues on every row (difference 0), as in S1-S3.
- G2, per draw: deep windows equal the registered windows (difference 0 in queues and times), as in S1-S3.
- G3, code: the evaluator, extended to the Nasdaq draws, reproduces the stored S1-S3 runs of TWAP on rp_u25 exactly.
A failed gate stops the plan until it is fixed; a fix is recorded before any test is computed.

## Policies (all frozen)

As S1-S3: the ten policies ov_twap_snes_s0..9 (no seed dropped; three equal TWAP), TWAP, AC with kT in {0.25, 0.5, 0.75,
1, 1.5, 2, 3} with grid and with continuous market orders, and the speed-matched clone of each overlay run (built per draw
from that run's own inventory paths, as in R2 and S3).

## Tests (Nasdaq ten-level book, extrapolation rule beyond it, h = 0, selling)

Mean and CVaR95 per run and draw, averaged over the three draws and ten seeds; days resampled jointly and paired, 10,000
resamples, seed 20261223, one-sided alpha = 0.05, Holm over N1-N3. The statistics are those of S1-S3 (v4c_report.py).
- **N1, below the frontier:** frontier regret D < 0, all 15 schedules (a13stats.frontier_D), rebuilt in every resample.
- **N2, tail:** CVaR95 below TWAP.
- **N3, more than speed:** CVaR95 below the speed-matched clones.
Power: 19 days, against 97 for S1-S3, so the intervals will be wider; this is known now and does not change the tests.

Descriptive (levels and intervals only, no test): every draw and seed; the mean against TWAP; D of the clones; the share
of market orders beyond the ten recorded levels; the same policies on the same draws with flat pricing beyond the record,
with h = 60 s, and when buying on mirrored books (the v4d settings and code).

## Readings fixed now

- N1-N3 supported: the result holds on a second venue with deeper books, for policies trained on the first. The paper
  says so and drops the single-venue caveat for this result (not for the rest of the study).
- N2 and N3 supported, N1 not: on Nasdaq the overlay lowers TWAP's tail beyond speed but does not beat urgency there.
- N2 not supported: the correction learned on IEX does not transfer to Nasdaq; the positive result is stated as
  venue-specific (trained on IEX, holds on IEX).
All outcomes are reported in RESULTS_V4.md and the paper, also if the direction reverses. No retraining on Nasdaq follows
from this plan (19 days cannot supply separate training, validation and test days).
