# PLAN v6: UrgencyBench, a multi-venue benchmark for learned order execution

Written 21 Dec 2026 (16:15 IST), after PLAN_V5_nasdaq.md was fixed and while its runs were starting, before any v5
result existed, and before any book, window or evaluation of the further venues below was built.

## Purpose

1. Fix a benchmark standard for learned execution on recorded order flow: tasks, baselines, metrics, statistical protocol
   and a scorer, so that any execution policy can be scored the same way (UrgencyBench v1).
2. Score the study's methods on every task (reference leaderboard; descriptive).
3. Test TWAP + SNES on every further venue (tests B1-B10, fixed here).

## Tasks (v1)

A task is a venue, its assets and its test days. Books are rebuilt to ten levels per side from order-level (ITCH-style)
or level-2 (crypto) data; the replay uses the recorded queues on ten levels, the extrapolation rule of the study beyond
them, and refill half-life h. Orders: 4,096 per draw with the registered sampler (sizes, horizons, kappa = k_ref), three
draws per task, selling unless stated.

| Task | Venue | Assets | Days | Draws (seeds) | Use before this plan |
|---|---|---|---|---|---|
| IEX-25 | IEX | 16 study stocks | 97 days Jan-Oct 2025 | rp_u25, b, c (existing, S1-S3) | never trained on |
| IEX-26 | IEX | 16 | 107 fresh days Jun-Nov 2026 | rp_fresh2, 3, 4 (existing, R1-R3) | never trained on |
| NQ | Nasdaq | 16 | 19 days 2019-2026 (PLAN_V5) | rp_nq, b, c (v5) | 11 days are the main study's Nasdaq training / validation days (flag) |
| NQ-HO40 | Nasdaq | 40 held-out stocks (configs v2_markets.ho40) | 8 days: 2025-12-08..12, 2026-05-15, 05-18, 06-12 | rp_ho, b, c (71001-3) | never trained on (held-out stocks, test days) |
| BX | Nasdaq BX | 16 | 9 days 2018-12-28..2020-01-30 | rp_bx, b, c (72001-3) | BX books never used; same dates as Nasdaq training days (flag) |
| PSX | Nasdaq PSX | 16 | the same 9 days | rp_psx, b, c (73001-3) | as BX |
| CHIX | Nasdaq Canada CHI-X | 21 Canadian stocks | 22 days 2020-08-31..09-30 | rp_cx, b, c (74001-3) | evaluation only (v2) |
| CRYPTO | Coinbase spot, Binance spot, Binance USD-M futures, Deribit perpetuals x BTC/ETH/SOL | 12 | 6 days, first of Jun-Nov 2026 (the v2 test split) | rp_cr, b, c (75001-3) | evaluation only (v2, X1) |

Day rule for new equity tasks: every listed day with books of all the task's assets, minus early closes; a stock-day
without events after processing drops that day for the task (reported). CRYPTO is included only if its ten-level build
passes G1 (it needs a new builder for level-2 data); otherwise it is reported as not built, with the reason.

Settings: primary = sell, h = 0, extrapolation rule. Stress (descriptive, TWAP + 14 AC + overlay + clones only): flat
pricing beyond the record, h = 60 s, buying on mirrored books (the v4d settings).

## Baselines and metrics (per task)

- Frontier: TWAP and AC with kT in {0.25, 0.5, 0.75, 1, 1.5, 2, 3}, grid and continuous market orders (15 schedules).
- Per run: mean implementation shortfall (hs), CVaR95 (hs), frontier regret D (the paper's Definition 1, all 15
  schedules), share of market orders beyond the recorded book. Per learned run: its speed-matched clone (deterministic
  schedule along the run's average inventory path per horizon) and the clone's CVaR95.
- Method level: average over seeds and draws; 95% intervals by the day bootstrap (10,000 resamples, days resampled
  jointly across policies), seed 20261224.
- Ranking: by D (lower is better); a method is "below the frontier" on a task only if D's whole interval is below 0.

## Methods (reference leaderboard; descriptive)

Tier A (every task, every stored seed, learned runs with their clones):
- Schedules (one run each): TWAP, VWAP, POV, AC calibrated, Obizhaeva-Wang, Cartea-Jaimungal, AC with passive orders and
  imbalance (ac_lo_imb), MMM (mmm:3, the CVaR-optimal policy of Min, Moallemi and Maglaras).
- Learned: PPO (stack@qr, 10), PPO with day randomisation (stack_dr@qr, 10), BRACE (brace@qrr, 5), BRACE + SNES
  (ppo_snes@qr, 5), SNES (5), ES (5), PPO + ES (5), AC + CEM (5), DDQN placement (5), MOPO (5), RAMBO (5), BRACE retrained
  on the IEX real book (W1c, ft@150, seeds 0-9), MMM + SNES (10), TWAP + SNES (10).
Tier B (every task, lower priority, no clones): every other method with a stored policy in the main study's checkpoints
(every stored seed). A Tier B column is reported for a task only when all its Tier B runs on that task are complete;
completion is listed.
Overlap flags: NQ, BX and PSX share dates with the main study's Nasdaq training days for all main-study methods (their
simulators were calibrated there); the leaderboard marks these cells. W1c and the overlays were trained on IEX days that
no task uses.

## Tests B1-B10 (TWAP + SNES, primary setting, three draws, Holm over the ten)

For each of BX, PSX, NQ-HO40, CHIX, CRYPTO: D < 0 (B odd) and CVaR95 below TWAP (B even), with the statistics of S1-S3.
If CRYPTO is not built, its two tests are reported as not run and Holm runs over eight.

## Gates

- G1 per asset: deep levels 1-3 equal the registered queues on every row (difference 0).
- G2 per draw: deep windows equal the registered windows (difference 0).
- G3: the benchmark evaluator reproduces stored runs exactly (v4d_eval on V4C passed; the scorer is checked on NQ).
- Existing runs (V4C, V4B, V5) are reused only where the evaluator was shown to reproduce them.

## Readings fixed now

- The leaderboard is descriptive. The paper reports, per task, how many methods lie below the frontier (interval below
  0), and the clone gap of each learned method, whatever they are.
- B1-B10: each supported test extends the TWAP + SNES result to that venue; each failed test is reported as a limit of
  it. If TWAP + SNES is below the frontier on fewer than half of the tasks, the paper says the result is venue-dependent.
- No method is retrained or selected on any task of this plan.

## Deliverables

brace_v3/bench/: task registry (JSON with file digests), the scorer (one command: policy + task -> scorecard JSON and a
table row), the build scripts for every venue, documentation of the policy interface and of the rules above, and the
leaderboard tables and figure used in the paper.
