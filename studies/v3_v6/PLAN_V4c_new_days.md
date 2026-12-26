# PLAN v4c: TWAP + SNES on the real 10-level book of days it has never met

Written 21 Dec 2026, after v4 (T20) and v4b (R1-R3) were known, and before any real 10-level book of the 2025 days was
built or any policy was replayed on one.

## Why

On the 107 fresh days, TWAP + SNES has a lower CVaR95 than TWAP (T20; R1, three new draws: 35.03 against 35.41) and than
its speed-matched clones (R2: 35.39). It does not have a lower CVaR95 than the best AC schedule (R3: 34.92, at a mean of
6.00 against 5.87). In the paper's own measure, frontier regret D, it then lies below the AC frontier on those days:
D = -0.094 hs [-0.150, -0.057] over the four draws, against grid and continuous orders together. That D was computed
after R1-R3 were seen, on the same 107 days, so it is post hoc. This plan tests it on new days.

## Data

The 97 IEX days of January to October 2025 (`rp_u25`; u25_days.json). Nothing in v3 or v4 was trained or selected on
them. Other policies, the MMM schedule and the MMM overlay were evaluated on them with the 3-level replay; no policy has
been replayed on their real 10-level book, and TWAP + SNES has not been run on them at all. They precede the training days
of TWAP + SNES (15 Dec 2025 to 14 May 2026), so the test is out of sample in time, but earlier in time.
- Deep books: built for the 16 stocks by the v3 builder (bounded memory); gate G1: levels 1-3 equal the registered queues
  on every row, difference 0.
- Orders: three draws of 4,096 selling orders: the registered draw rp_u25 (seed 2971) and two new ones, rp_u25b (seed
  52971) and rp_u25c (seed 52972), with the registered sampler. Deep windows with the exact gate.

## Policies (all frozen)

The ten T20 policies `ov_twap_snes_s0..9` (no seed dropped, three equal TWAP), TWAP, AC with kT in {0.25, 0.5, 0.75, 1,
1.5, 2, 3} with grid and with continuous market orders, and the speed-matched clone of each overlay run.

## Tests (real 10-level book, h = 0, kappa = k_ref)

Mean and CVaR95 per run and draw, averaged over the three draws and ten seeds; days resampled jointly and paired, 10,000
resamples, seed 20261221, one-sided alpha = 0.05, Holm over S1-S3.
- **S1, below the frontier:** frontier regret D < 0. D is the paper's Definition 1 (a13stats.frontier_D) with all 15
  schedules, rebuilt inside every resample.
- **S2, tail:** CVaR95 below TWAP.
- **S3, more than speed:** CVaR95 below the speed-matched clones.
Secondary (levels and intervals only): the mean cost against TWAP; D against the grid and the continuous frontier
separately; D of the clones, as a control that should be near 0; every draw and seed.

## Readings fixed now

- S1 supported: on new days a learned correction lies below the AC urgency frontier on the real book. This would be the
  first learned method of the study to do so, and the paper says so, with its size.
- S1 not supported: the fresh-day D stays a post hoc result that did not replicate, and the paper says that.
- S2, S3: the fresh-day gains over TWAP and over the clones do or do not hold on new days.
All outcomes are reported, also if the direction reverses. No further test of these policies follows on these days.
