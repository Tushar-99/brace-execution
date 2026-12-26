# PLAN v4: BRACE's learned correction as an overlay on the strongest schedules

Written 19 Dec 2026 (13:26 IST), before any v4 code was written or run. PLAN_V3*.md, their amendments and all v3
results are unchanged and stay reported as they are.

## Why (data-driven motivation, stated openly)

Two v3 findings leave BRACE behind a classical schedule:
- **Fresh days (3-level registered replay):** the CVaR-optimal schedule of Min, Moallemi and Maglaras (MMM, κT = 3) has
  the lowest CVaR95 of all methods (15.83), below BRACE + SNES (16.93).
- **The real 10-level book (h = 0):** TWAP is best (33.74); retraining BRACE on that book (W1c) reached 40.88, and
  TWAP was also the validation-best schedule.

In BRACE, the tail gain of BRACE + SNES came from a bounded evolutionary correction (SNES) of a base policy. In
development (64-method audit, 11 replay sets), evolutionary corrections on top of a calibrated Almgren–Chriss schedule
lowered its pooled CVaR95 from 22.82 to 16.64. This round asks whether BRACE's correction, placed on top of the
strongest schedule of each setting, lowers that schedule's tail on untouched data. It was chosen after seeing the v3
results; the tests below are new and use no data for training or selection that they are tested on.

## Arms

Both arms use BRACE's SNES correction exactly as in BRACE + SNES (`ppo_snes@qr`):
- **Correction:** ESResidualPolicy, bound b = 2.0, κ-interaction on; logits = base one-hot + b·tanh(linear in [base
  features, observation, 1]).
- **Search:** SNES with population 32, 6,144 orders per generation, σ = 0.05, ρ = 10, bin ranks, 200,000 orders.
- **Snapshots:** 5 snapshots.
- **Selection:** per seed, the snapshot with the lowest validation fitness (mean + ρ · mean CVaR violation over 4
  budget bins). θ = 0, which is the base schedule itself, is always a candidate, so a correction is kept only if it
  helps on validation data.

**X-A: MMM + SNES (3-level simulator).**
- Base: MMM, κT = 3, as evaluated in the paper. Base features: inventory/Q, elapsed steps/N, MMM's child in TWAP
  slices, MMM's running quantile.
- Training: the plain QR training simulator (the BRACE + SNES training family).
- Selection: the validation-period simulator, as in v2.
- Seeds: 0–9.

**X-B: TWAP + SNES (real 10-level book).**
- Base: TWAP, as the Almgren–Chriss schedule with κT = 0.01. This must equal TWAP on dv_val exactly (cost per order);
  if not, a TWAP base is implemented and checked the same way before training.
- Training: the W1c training pool (DeepReplaySim, h = 0, 99 IEX days). Each generation uses one horizon, drawn as
  the v2 sampler draws it, and 6,144 windows of that horizon drawn from the pool (seeded by seed and generation);
  q and κ come from the v2 sampler.
- Selection: dv_val (17 validation days, 2,048 windows), with the same fitness, each window's own horizon, and κ
  uniform over the v2 range.
- Seeds: 0–9.

## Tests (once, after the selections are written)

Day-clustered paired bootstrap over trading days, 10,000 resamples, seed 20261219, one-sided α = 0.05, Holm over the
family T18–T20. CVaR95 per seed, averaged over the 10 seeds, as every v3 test.

| Test | Claim | Data | Orders |
|---|---|---|---|
| T18 | X-A CVaR95 below MMM | the 107 fresh days, registered replay, κ = 18.58 | 4,096 |
| T19 | X-A CVaR95 below MMM | the 97 untouched 2025 days, selling | 4,096 |
| T20 | X-B CVaR95 below TWAP | the 107 fresh days, real 10-level book, h = 0 | 4,096 |

Reported beside them as levels (mean and CVaR95, never as differences): TWAP, AC grid, MMM, BRACE, BRACE + SNES, the
base and its overlay; X-A on buying (fresh, price-mirrored) and on the real book; X-B at h = 10 s, 60 s and inf; the
validation tables, the chosen snapshots (including how many seeds kept θ = 0) and the training curves.

**Readings fixed now:**
- **T18 (and T19) supported:** BRACE's learned correction lowers the tail of even the CVaR-optimal schedule on
  untouched days; BRACE works as a tail-insurance layer on top of the best known schedule.
- **T20 supported:** the correction also lowers TWAP's tail where TWAP is best, on the real book.
- **Not supported:** the correction does not improve that schedule; reported as such, in the paper as well.

## Compute and failures

CPU cluster (lowpr), BRACE_DEVICE=cpu, as amendment 5. A run that fails for a technical reason is rerun with the same
seed. No seed is dropped, and no setting changes after training starts; any change of plan is written as an amendment
before the affected runs.
