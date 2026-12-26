# BRACE v3: mitigating the study's limitations (plan)

Written 2026-12-02, before any v3 result existed (sha256 in `PLAN_V3.sha256`). Code: `code/` is the git branch `v3`
of `BRACE_v2/full_implementation` (commit recorded with every output). v2 results are read, never written.

## Limitations and their workstreams

| # | Limitation (slide 15 / co-author review) | Workstream | Phase |
|---|---|---|---|
| L1 | Market orders are priced on 3 visible levels; deeper volume is extrapolated | **W1** real 10-level depth: W1a rebuild every replay event's book at 10 coarse levels from the raw 10-level books (same events, same AES units); W1b re-evaluate frozen policies on the real deep book; W1c deep-book-aware simulator (K = 10) and retraining | 1: W1a, W1b. 2: W1c |
| L2 | The adversary's benefit is not confirmed on fresh data | **W2** aggressive adversary checks: W2a test-time worst-case adversary in the simulator at a grid of budgets, every frozen policy; W2b confirmatory adversarial-vs-plain test with 10 seeds where the effect was largest (15 min, crypto), on unused days; W2c training-budget dose-response | 1: W2a. 2: W2b, W2c |
| L3 | Only the arrival-price benchmark | **W3** benchmarks: W3a every stored and new order re-scored against interval VWAP of recorded market trades, interval time-weighted reference price, end-of-horizon reference price (plus arrival); W3b VWAP-aware objective (retraining); W3c the strongest baselines (Min-Moallemi-Maglaras CVaR-optimal, continuous AC grid) in every v3 evaluation | 1: W3a, W3c. 2: W3b |
| L4 | Recorded flow does not react to the policy | **W4** persistent impact on the real deep book: executed volume refills with half-life h in {0, 10, 60, inf} s; W4b half-life measured from depth recovery after large recorded market sells in the 10-level books | 1 |
| L5 | Horizons 3-15 minutes | **W5** 30- and 60-minute horizons on the fresh IEX days (same windows rule, longer draws): schedules, MMM and frozen policies; retraining for long horizons if the time input does not generalise | 1: evaluation. 2: retraining |
| L6 | Urgency-tuned AC and CVaR-optimal control reach comparable tails | **W6** BRACE residual over a CVaR-optimal prior (MMM / urgent-AC schedule as the expert prior), evaluated against the AC and MMM frontiers | 2 |
| L7 | Few independent days | all fresh draws (rp_fresh..rp_fresh4) and U25 pooled where a test allows; crypto days of 18-26 Nov 2026 for W2b | 1-2 |
| L8 | Provenance | v3 is a git branch; outputs carry the commit; plans hashed before runs | 1 |
| L9 | Unequal training budgets | equal-budget retraining of the learned families | 2 |

Phase 1 runs on CPU (SLURM `lowpr,week`), each set on the vector-instruction class of its stored files (BRACE_v2
analysis_ac_frontier ADDENDUM_1). Phase 2 needs the DGX and is planned separately before it starts.

## Gates (before any result of a workstream is used)

- **G1 (W1a)** for every event row, deep bins 1-3 equal the registered queues exactly (bid and ask); events, times,
  sizes and prices are the registered ones.
- **G2 (W1b)** at h = 0, every order whose market orders never reach beyond the visible levels costs exactly what the
  registered replay gives (max |difference| <= 1e-4 hs over those orders; TWAP and BRACE checked).
- **G3 (W3a)** the arrival benchmark recomputed from the windows equals the stored cost (identity check), and the VWAP
  is defined on >= 95 % of orders (else the benchmark is reported only where defined).

## Tests fixed in advance (phase 1)

Data: fresh IEX days (rp_fresh, 107 days, selling, 4,096 orders); paired, days resampled (day-clustered bootstrap,
10,000 resamples, seed 20261202); one-sided alpha 0.05; Holm over T1-T4.

- **T1 (W1, real deep book, h = 0)**: BRACE (stack, 10 seeds) CVaR95 below TWAP.
- **T2 (W1)**: BRACE + SNES (5 seeds) CVaR95 below TWAP.
- **T3 (W4, real deep book, h = 60 s)**: BRACE CVaR95 below TWAP.
- **T4 (W3, interval-VWAP benchmark, registered replay)**: BRACE CVaR95 below TWAP.

Reported beside every test (descriptive): mean cost, the same for adversarial BRACE, MMM (kT = 3), the AC grid, and the
A14 extrapolated deep book; levels side by side (no "minus TWAP" headline). W2a, W4b, W5 and W3a on the 11 study
replay sets are descriptive with day-clustered intervals.

## Reading

A test is supported when its Holm-adjusted one-sided p < 0.05. Failures are reported as prominently as successes.
