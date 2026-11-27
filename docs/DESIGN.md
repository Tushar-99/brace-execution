# BRACE v2: design

BRACE v2 extends the BRACE execution study without changing its direction: execution policies are trained in
order-flow simulators calibrated to real order books, compared with classical schedules, and tested for transfer to
days, stocks and simulator families they never saw. It keeps the queue-reactive simulator stack, the methods of the
earlier studies, the half-spread cost unit and the seed-level statistics. It changes four things, each backed by
published work (docs/LITERATURE.md), and it replaces the single test day of the Nasdaq-2025 study with 10 training
days, 2 validation days, 5 test days and 3 later-test days on 16 stocks.

Earlier studies, unchanged: ../../BRACE (original, 2012 LOBSTER day), ../../BRACE_N25 (Nasdaq 2025, parts 1-2 and
stage D). Their code and data are read, never written; v2 works on a copy of the code in `src/`.

## 1. What the earlier studies found

| Study | Finding that v2 builds on |
|---|---|
| Original (2012) | Constrained-adversary training is not supported; exploitation detection and the behaviour-prior residual work |
| N25 part 1 | The PPO -> evolution hybrid is not clearly better than PPO (1 of 6 comparisons) |
| N25 part 2, stage D | The calibrated Almgren-Chriss schedule beats PPO on all registered comparisons, including 5 fresh stocks; no learned method beats it; limit-order strategies (TWAP with limit orders, DDQN placement) are far cheaper on the most active fresh stocks (NVDA, TSLA), an unregistered observation |
| N25 limitations | One test day; five training days; asset constants from December 2025 mis-describe later days (INTC price change); the first policy evaluated on a new simulator got different random draws |

## 2. Changes

### 2.1 Full data with per-day normalisation (data scale-up and a calibration fix)

* Days (full-data plan, option A): training = the 10 Nasdaq sample days of 2019-2021; validation = 2021-08-13 and
  2025-11-28 (an early close, 13:00 New York, handled by a per-day session end); test = 8-12 December 2025; later
  test = 15 and 18 May and 12 June 2026.
* Stocks (docs/stock_roles.json, seed 20261118): 12 training and 4 held-out stocks (2 large-tick, 2 small-tick) from
  the 16-stock universe, and 4 untouched stocks never used for any choice.
* Normalisation: between 2019 and 2026 AMZN and GOOG split 20:1, NVDA, TSLA, AVGO and AAPL split too, and spreads
  moved from 50 ticks to 1-2 ticks for some stocks. The earlier builder fixed every asset constant on the training
  days. v2 takes the coarse tick (and hysteresis) from each day's own median spread and normalises every queue and
  event size by the day's own average event size (Huang, Lehalle & Rosenbaum 2015 normalise by the average event
  size; v2 does it per day). Price, tick in bps, daily volume, volatility and event rate are stored per day and per
  period; every simulator uses the constants of its own period. One cost unit (half a coarse tick) is then about
  half the day's spread, as the study defines it.
  Code: `src/brace/data/itch.py` (process_asset), `src/brace/calib/fit.py` (split_constants, build_tables),
  `src/brace/calib/seqdata.py`, `src/brace/eval/fidelity.py`, `src/brace/data/lobster.py`.

### 2.2 Day-randomised training (`stack_dr`)

PPO is trained on the pooled training-period simulator in every earlier study. v2 adds the same PPO trained with
domain randomisation over real days: before every rollout, one of two half-size environments receives the
queue-reactive tables calibrated on one training day drawn at random (`scripts/v2_day_tables.py`,
`src/brace/exp/methods.py` stack_dr / copy_tables_). Evidence: dynamics randomisation gives policies that hold up
under calibration error (Peng et al. 2018); training on an ensemble of models instead of one maximum-likelihood
model generalises better (EPOpt, Rajeswaran et al. 2017; v2 uses its beta = 1 case); execution agents trained under
time-varying liquidity beat benchmarks where liquidity is not constant (Macri & Lillo 2024). Hypothesis H_DR.

### 2.3 Limit-order-aware Almgren-Chriss (`ac_lo`, `ac_lo_imb`)

Two new schedules turn the stage-D observation into a registered hypothesis (H8):
* `ac_lo`: the Almgren-Chriss trajectory with each child order posted at the best quote and a market order whenever
  the order falls behind its own trajectory by more than tau (Cartea & Jaimungal 2015: limit orders earn the spread,
  market orders keep the inventory on schedule);
* `ac_lo_imb`: passive only while the queue imbalance favours a seller and the order is on schedule (Cartea,
  Donnelly & Jaimungal 2018 and Lehalle & Mounjid 2017: the imbalance predicts the next price move and the risk of
  adverse selection of a resting order).
Urgency, tau and the imbalance threshold are chosen on the training simulator by the objective of `ac_cal`. The
original catch-up rule measured "behind" against the TWAP line for every schedule; v2 measures it against the
policy's own trajectory (`src/brace/baselines/schedules.py`).

### 2.4 Evaluation with days as tasks (Agarwal et al. 2021; Henderson et al. 2018)

Per-day evaluation sets (one queue-reactive simulator per test and later-test day, training and held-out stocks: 16
tasks) are added to the period sets. Besides the seed-level tests of the earlier studies, v2 reports the
interquartile mean with stratified bootstrap intervals, probability of improvement and performance profiles, and a
hierarchical (day x seed) bootstrap. A warm-up evaluation on every new simulator gives all policies the same random
draws (the earlier studies' common-random-numbers caveat).

### 2.5 Simulator realism metrics (Nagy et al. 2025, LOB-Bench; Vyetrenko et al. 2019, Get Real)

Distributional distances between real test days and every simulator family for spread, best-queue sizes, queue
imbalance, inter-event times, event-type shares and mid-price returns at 10 s and 60 s (Wasserstein-1, KS).

### 2.6 Calibration cost

Ten training days on 16 stocks are about ten times the Nasdaq-2025 data. The neural fits (residual, generative,
MDQR, Hawkes, bootstrap refits) use the first 150,000 queue-reactive events of every day (all 10 days kept); the
queue-reactive tables use every event. With several training days, the likelihood budget of the adversary comes from
the design document's day-level bootstrap (4 resamples of the 10 days) instead of 30-minute blocks of one day.

## 3. Experiments

| Block | Sets | Policies |
|---|---|---|
| Primary | v2_test, v2_oot, v2_heldout_test + v2_heldout_oot | all |
| Validation | v2_val | all |
| Per day | v2_dayT_<date>, v2_dayH_<date> (8 days x 2 stock groups) | all |
| Unseen simulators | e5_knn, e5_abm, e5_gen | all |
| Shifts | e9_hivol, e9_horizon, e9_size | all |
| Perturbations | e13_* (6) | headline methods and schedules |
| Risk budget | e8, 10 budget levels | stack, stack_dr, ppo_es, es (seeds 0-4), ac_budget |
| Realism | real test days vs qr, qrr, hawkes, sdhawkes, mdqr, gen, knn, abm | - |

Rules: configs/v2_prereg.yaml (written before any v2 run).

## 4. What v2 does not change

The simulator core, the action space, the cost definition, the PPO / evolution / DQN implementations and their
settings, and the statistics of the earlier studies. The earlier verdicts stand; v2 reports its own.
