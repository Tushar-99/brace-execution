# A13: analyses requested after the independent review (plan fixed before any of them ran)

Written 2026-11-27 ~20:50 IST by the review session, at the user's request ("go ahead with all these improvements, run
the code and give me the complete results"), **before** any evaluation below ran and **before** any IEX day after
2026-06-12 was read. Hash in `PLAN.sha256`. Single-author registration: the co-author has not signed it (same
limitation as configs/v2_prereg.yaml). Everything except E5 is exploratory. The study's folders are read, never
written, except the provenance step P (code snapshot, `code_version()` fix, git, run-log entry). Outputs:
`/wd/users/s24124/BRACE_v2/review_A13/out/`.

Conventions (as the study): cost = implementation shortfall in half-spreads (hs; bps reported beside it); per run, mean
and CVaR95 = mean of the worst ceil(5 %) orders; method value = mean over its runs; 11 replay sets (held-out stocks =
rp_heldout_test + rp_heldout_oot pooled per run); the A9 replay evaluation exactly (cached windows, `evaluation._draws`
at kappa = k_ref, discarded warm-up TWAP evaluation, CPU, 2 torch threads, registered fill rule). Per-stock CVaR95 =
average over stocks of each stock's CVaR95 (secondary). Trading day of an episode = `meta[:, 0]` of its replay window.

**Gate (every replay job):** stored runs re-evaluated by the new code must reproduce their stored per-order costs within
1e-4 hs (cross-node float32 rounding of up to 2.3e-5 hs was observed on 2026-11-27); otherwise the job stops.

## E1 Risk-matched urgency frontier (replay)
Schedules (frozen, no training or selection): AC-MO = `SchedulePolicy("ac", 0, kappaT)`; AC-passive = the `ac_lo` form
(placement 1, behind_mo 0.05, own schedule); AC-cont = exact AC holdings sold by continuous market orders; cTWAP_k =
Q/k per decision for k decisions (continuous market orders), k = 4..10. kappaT in {0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16,
24, 32}. Compared policies: the stored episodes of all 63 methods; focus `stack` (10 seeds), `ppo_snes` (5), `brace` (5).
- Frontiers: F_AC = efficient points (not dominated in mean and CVaR95) of AC-MO; F_S = efficient points of all new
  schedules plus the 14 stored schedules.
- D = policy mean minus the frontier mean linearly interpolated at the policy's CVaR95 (efficient points sorted by
  CVaR95); "not reachable" if the policy's CVaR95 is below the frontier's smallest. Per set and on the 11-set average.
- Interval: two-way bootstrap, 4,000 resamples: trading days resampled within period (shared by every set and policy
  that holds them; LOBSTER day fixed) and the policy's seeds resampled; the frontier is recomputed in every resample.
- Reading: D interval above 0 -> the policy pays more than classical urgency for the same tail; below 0 -> it improves
  on the frontier; otherwise inconclusive.

## E2 Trajectories, trajectory-matched clones, effective urgency
Logged re-evaluation (gate applies) of `stack` (10), `ppo_snes` (5), `brace` (5), `stack@qrr` (5), `mopo` (5),
`ppo_dr`/`ppo_mv` seed 0, `twap`, `ac_cal`, `a9_kl` on the 12 replay component sets: inventory left after each decision
interval, child sizes, market/limit counts. Clones (deterministic, continuous market orders, same windows) of `stack`,
`ppo_snes`, `brace`, `stack@qrr`, each run: G = its mean holdings path per horizon T on that set; A = per (stock, T).
Clones are a decomposition tool fitted in-sample, not deployable baselines.
- Metrics: policy - clone (mean, CVaR95); share of the policy's CVaR95 reduction vs TWAP reproduced by the clone,
  (CVaR_TWAP - CVaR_clone) / (CVaR_TWAP - CVaR_policy); effective urgency kappaT_eff = least-squares fit of the AC
  holdings curve to the run's mean holdings path.
- Predictions: clone G reproduces >= 70 % of `stack`'s and `ppo_snes`'s tail reduction; kappaT_eff(`brace`) >
  kappaT_eff(`stack@qrr`).

## E3 Is the adversary's direction what matters? (training, cluster GPUs)
Three arms, seeds 0-4, family qrr, the study's config and budget, trained on the same cluster GPUs (torch 2.1.2) so
hardware is matched: `brace_hw` (the adversary as in the study), `brace_rand` (the adversary update replaced by a fixed
random direction with the norm path of the stored `brace` seed: Phi_t = n_t R, R a unit-Frobenius Gaussian matrix drawn
with seed 13000 + s, n_t = that seed's `adv_phi_norm` after update t in results/runs/train_hist), `stackqrr_hw` (no
adversary). Evaluation: the 12 replay component sets (CPU, logged) and the simulator sets v2_test, v2_oot,
v2_heldout_test, v2_heldout_oot, e9_hivol, e9_horizon, e9_size (study code, outputs here).
- Contrasts per set (seed bootstrap 5 vs 5, 10,000): adv - none, rand - none, adv - rand, on CVaR95 and mean.
- Reading: if rand - none matches adv - none on most simulator sets, the effect is perturbation, not adversarial
  direction. Prediction: `brace_rand` reproduces >= 50 % of `brace_hw`'s simulator CVaR95 reduction.

## E4 Replay with persistent impact and a deeper book (sensitivity)
A ReplaySim subclass changes only the policy's market orders: (a) beyond the K visible bid levels the book continues
with levels of the mean visible size at prices pref - (K + 0.5 + i) (replaces "everything at level K + 1"); (b) the
policy's executed market-sell volume D is replenished with half-life h: each market order first skips D units of
depth, then fills; D grows by the executed volume and decays between orders. h in {0 (deep book only), 60 s, infinite
(no replenishment within the episode)}. Resting orders and the reference price are unchanged (stated limitation).
Policies: `twap`, `ac_cal`, `a9_kl`, AC-MO kappaT in {0.01, 1, 2, 4, 8, 32}, cTWAP k in {4, 6, 8}, `stack` (10),
`ppo_snes` (5), `brace` (5); the 12 replay component sets.
- Metrics: means, CVaR95, rank correlation with h = 0, D against F_AC under each h.
- Prediction: the tail advantage of urgent policies over TWAP shrinks as h grows.

## E5 Confirmatory test on fresh, never-used days (IEX, out of time)
Data: every IEX DEEP+ day on disk dated 2026-06-15 to 2026-11-13, the 16 stocks of the IEX universe (FB = META), books
already rebuilt in BRACE/data/iex/lobster; a day is dropped only if its recorded data end before 15:50 New York
(mechanical). No day in this range has been used by any analysis, and none is looked at before this plan is hashed.
Events by the study's pipeline (brace.data.itch.process_asset, per-day normalisation) into review_A13; the tables
(constants) of this period from the same days, as for every replay set; no simulator is fitted; no policy is trained,
tuned or selected on these days.
Set `rp_fresh`: 4,096 episodes, seed 2913, the study's episode draws, registered fill rule.
Policies (frozen as stored): `stack` (10), `ppo_snes` (5), `brace` (5), `twap`, `ac_cal`, `a9_kl`, the AC-MO grid of E1,
cTWAP k = 4..10.
- **C1 (replication):** CVaR95(`stack`) - CVaR95(`twap`) < 0.
- **C2 (the critical test):** D of `stack` against F_AC < 0, i.e. the plain policy beats the classical urgency frontier
  (if its CVaR95 is below the frontier's smallest, D is taken at that endpoint and counted as supporting).
- One-sided tests at 0.05, Holm over C1 and C2. Unit hs. p = share of two-way bootstrap resamples (days and `stack`
  seeds, 10,000) with the statistic >= 0.
- Secondary (not confirmatory): the same for `ppo_snes` and `brace`; bps; per-stock CVaR95.
- Predictions: C1 supported; C2 not supported.

## E6 Training-budget sensitivity (PPO)
`stack` (family qr) retrained on the cluster GPUs with 20 (hardware control) and 200 iterations (10x, the evolution
methods' episode budget), seeds 0-2. Evaluated on the 12 replay sets, v2_test and v2_oot. Contrast 200 - 20 per set
(seed bootstrap). Reading: whether the plain policy's ranking is a budget artefact.

## E7 Statistical re-analysis of stored results (no new runs)
(a) Two-way bootstrap (days x seeds) for `stack` - `twap`, `ppo_snes` - `twap`, `stack` - `a9_kl`, `ppo_snes` - `a9_kl`,
`brace` - `stack@qrr` (mean, CVaR95; 11-set average); (b) bps and per-stock CVaR95 versions; (c) White's reality check
(day-cluster bootstrap, recentred max) for "the best of the 19 BRACE-stack variants has a lower 11-set CVaR95 than
`a9_kl`" and "... than `twap`"; (d) the A8 benchmark: pairwise Wilcoxon signed-rank tests over the 24 ranked sets for
`brace` against `stack`, `ac_cal`, `twap`, `a9_kl`, `ddqn_mo`, Holm, instead of Nemenyi; (e) Benjamini-Hochberg over
the per-set `brace` - `stack@qrr` seed-bootstrap p-values (all sets holding both).

## E8 Simulator-replay agreement
For the 11 matched simulator/replay pairs: Spearman and Pearson correlation of the 63 method-level means and CVaR95
(hs and bps).

## P Provenance (study folders written)
(1) sha256 manifest and tarball of full_implementation/{src, scripts, configs, tests, tools, docs, requirements.txt,
environment.yml} as of now, before any change; (2) `utils/common.code_version()` hashes the code root's src (bug fix;
the snapshot keeps the old code); (3) git repository for code and docs only; (4) `pip freeze` of the cluster venv; the
DGX environment is recorded from the run registry (no DGX access); (5) a dated entry in docs/PROGRESS.md.

Not done in A13 (stated, with reasons, in the report): equal budgets for every method family; recalibration of the
test-period simulators; plausibility on the policy's own states (research); benchmark release (licences unreviewed).
