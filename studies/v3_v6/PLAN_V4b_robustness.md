# PLAN v4b: is the gain of TWAP + SNES on the real book real, and is it more than speed?

Written 20 Dec 2026, after the v4 results (T18-T20) were known and before any number below was computed.
PLAN_V4_overlay.md and its results are unchanged: T18 and T19 not supported, T20 supported (CVaR95 33.41 against TWAP
33.74 on rp_fresh, real 10-level book, h = 0).

## Why

T20 is a small effect on one draw of windows. The paper's own protocol asks two more things of every learned gain:
does it replicate, and is it more than a change of speed? This plan answers both with the ten frozen T20 policies
(`ov_twap_snes_s0..9`, three of which kept TWAP itself). Nothing is retrained or reselected, and no seed is dropped.

## Data

The three further draws of windows of the fresh study, rp_fresh2, rp_fresh3 and rp_fresh4 (4,096 orders each, the 16
stocks, the same 107 days), drawn in November 2026 for H_A and never replayed on the real 10-level book. Their deep
windows are built now by the v3 builder, with its exact gate (recorded queues and event times must match, difference 0).
They are new orders on the same days, so this replicates over orders and times of day, not over days.

## Tests (real 10-level book, h = 0, kappa = k_ref)

CVaR95 per run and per draw, averaged over the three new draws and the ten seeds. Trading days are resampled jointly for
all draws and policies (paired, 10,000 resamples, seed 20261220), one-sided alpha = 0.05, Holm over R1-R3.

- **R1, replication:** TWAP + SNES below TWAP.
- **R2, more than speed:** TWAP + SNES below its speed-matched clone. The clone (cloneG, as H_A) sells each run's mean
  holdings path per horizon with continuous market orders on the same windows.
- **R3, more than urgency:** TWAP + SNES below the best classical schedule, where "best" is the lowest CVaR95 among TWAP
  and AC with kT in {0.25, 0.5, 0.75, 1, 1.5, 2, 3}, each with grid market orders and with continuous orders (15
  schedules). The minimum is taken again inside every resample, which favours the schedules.

Secondary, reported with intervals and without a claim of support: the mean cost of TWAP + SNES and TWAP; R2 and R3 on
rp_fresh; levels per draw and per seed.

Gate: on rp_fresh the logged evaluation used here must reproduce the stored T20 costs of all ten policies and TWAP
within 1e-4 hs per order.

## Readings fixed now

- R1 supported: the V20 gain replicates on new orders. Not supported: V20 is reported as not replicated.
- R2 and R3 supported: the gain is state-dependent, beyond speed and beyond any AC urgency on the real book. If either
  fails, the paper says that the gain is not shown to exceed speed (R2) or classical urgency (R3).
- Whatever the outcome, the size is reported as levels, and the paper calls this analysis post hoc to v4.
