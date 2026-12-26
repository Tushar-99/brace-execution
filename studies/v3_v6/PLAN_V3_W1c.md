# PLAN_V3 W1c: BRACE trained on the real 10-level book, selected on validation days, tested once on the fresh days

Written 3 Dec 2026 (16:55), after T14 and before any W1c data were built, any W1c policy was trained, or anything was
evaluated on the W1c days. PLAN_V3.md and amendments 1-5 are unchanged. Amendment 4 fixed the rule that put W1c first
in the next round, because T1 (BRACE below TWAP on the real deep book) was not supported.

## Why, and how this differs from amendment 4's wording

Every learned policy in v3 was trained on the 3-level queue-reactive simulator and then priced on the real 10-level
book, where large early market orders sweep deep levels. The open question is whether BRACE's tail loss there
(T1) comes from training on a book that is too shallow. Amendment 4 named one way to answer it: a K = 10 queue-
reactive calibration of the training simulator. That needs a 10-level event model whose fit cannot be checked in
this round. This plan answers the same question more directly: BRACE is trained in the environment of the T1 test
itself, the replay of recorded IEX order flow on the real 10-level book (DeepReplaySim, h = 0), on days that no test
uses, and is then tested once on the fresh days, as T1 was.

Stated limitation: the recorded flow does not react to the policy, in training as in every replay result. A policy
trained here can use that only as far as the test also allows it, and the test is the same replay.

## Data (no test day is used)

- Training days: every IEX DEEP+ day on disk dated 2025-12-15 to 2026-05-14 with books of all 16 stocks (99
  candidates), minus early closes by the fresh-day rule (median over the 16 stocks of the day's last book time
  before 57,000 s). Split "train".
- Validation days: 2026-05-19 to 2026-06-11 by the same rules (17 candidates). Split "val".
- Not used: the study's test days (2025-12-08..12, 2026-05-15, 2026-05-18, 2026-06-12), its validation days
  (2025-11-14, 2025-11-28), all of 2025 before them (U25 and the IEX retraining days), and the fresh days (from
  2026-06-15).
- Built by the pipeline of the fresh days: brace.data.itch.process_asset (per-day normalisation), constants tables
  per split (brace.calib.fit.build_tables; constants only, no simulator is fitted), deep tables by
  build_deep_lowmem with gate G1 (deep bins 1-3 equal the registered queues exactly on every row), windows by the
  gather builder (build_win.py) and deep windows by deep_windows_lowmem with its gate (registered queues and times
  read back exactly). A failed gate stops W1c until it is explained.
- Training pool: 4 chunks of 8,192 windows (window seeds 41000-41003), each chunk 8 sets of 1,024 episodes. Set j of
  a chunk has the 3-minute horizon (j even) or the 6-minute horizon (j odd): v2's training sampler draws one horizon
  per batch from {3, 6} minutes. 32,768 training windows; stock round-robin, day and start uniform (episode_windows).
- Validation set dv_val: 2,048 windows drawn like the registered sets (episode_draws: horizon 3 or 6 minutes per
  episode, q/V log-uniform in [0.0005, 0.003], kappa = k_ref), seed 3917.

## Training

As v2 BRACE (`stack@qr`) unless stated: configs, prior, kappa range (k_lo 14.86, k_hi 22.31, k_ref 18.58),
network, PPO hyper-parameters, dual, q range, horizons, entropy annealed over the run. Root brace_v3/roots/w1c mirrors
roots/cpu_main (configs, prior, kappa range md5-identical). Environment: DeepReplaySim at h = 0 on the training
pool. Each iteration draws one set of the pool (seeded), sets the horizon to the set's horizon, and draws q and
kappa from the v2 sampler. 200 iterations (204,800 orders); snapshots every 25 iterations. CPU cluster
(BRACE_DEVICE=cpu, as amendment 5).

- Arm `ft`: starts from BRACE of the same seed (v2 `stack@qr_s<seed>`, actor-critic weights), new dual.
- Arm `pr`: starts from the prior, as BRACE's own training does.

## Selection (validation days only)

- Dev runs: both arms, seeds 0, 1, 2. Every snapshot (25, 50, ..., 200) is evaluated greedily on dv_val
  (DeepReplaySim, h = 0, kappa = k_ref).
- Choice: the (arm, iteration) with the lowest validation CVaR95, averaged over the 3 seeds. If two are within
  0.1 hs, the one with fewer iterations, then `ft`.
- Schedule baseline: TWAP and AC with kT in {0.5, 1, 2, 3, 4, 6} on dv_val; the lowest validation CVaR95 is "AC-val"
  (TWAP if it is lowest).
- Final policy: the chosen arm stopped at the chosen iteration, seeds 0-9. Seeds 0-2 are the dev runs' snapshots;
  seeds 3-9 are trained with the same code to the same iteration.
- The selection is written to out/W1c/selection.json before any W1c policy is evaluated on a fresh day.

## Test (fresh days, once)

The 4,096 registered fresh episodes on the real 10-level book, exactly the setting of T1 (W1 deep windows, h = 0,
kappa 18.58). Day-clustered paired bootstrap over the 107 days, 10,000 resamples, seed 20261207, one-sided alpha
0.05, Holm over the three tests.

- T15: W1c BRACE (10 seeds) CVaR95 below TWAP.
- T16: W1c BRACE CVaR95 below BRACE (v2, 10 seeds).
- T17: W1c BRACE CVaR95 below AC-val (if AC-val is TWAP, T17 is T15 and is reported once).

Reported beside them, as levels (mean, CVaR95, day-clustered intervals), never as differences to TWAP: W1c BRACE
next to every W1 h = 0 policy; W1c BRACE at h = 10 s, 60 s and inf (descriptive); W1c BRACE on the 3-level registered
replay of the fresh days (descriptive); the shares of orders that go beyond the visible and the real levels; the
training curves; the validation table of every arm, snapshot and schedule.

Reading fixed now. T15 supported: the deep-book reversal of T1 is a limit of the training simulator, and training on
the real book removes it (in replay). T15 not supported, T16 supported: training on the real book helps BRACE but
does not beat the slow schedule. Neither: the reversal is not explained by the training book alone.

## Compute rule

A run that fails for a technical reason (node failure, memory, missing path) is rerun with the same seed. If a PPO
iteration takes more than 8 minutes on the CPU nodes, the iteration count is not changed; the runs move to the DGX
with the same code, and this is recorded.
