# BRACE v2: complete experimental design

Status: 2026-11-19. Core study complete (training, evaluation, report); extension evaluation (amendment A6) running;
amendment A9 (forty more held-out stocks, replay of the recorded order flow; section 10) built, checked and running.
Every statement below is taken from a file in this folder; the source is named so it can be checked.

Sources of truth: `configs/v2_prereg.yaml` (rules, written before any v2 run), `configs/base.yaml` (task and training
settings), `docs/stock_roles.json` (stock roles), `docs/DESIGN.md` (what v2 changed and why), `src/brace/exp/evaluation.py`
(`eval_sets`: every evaluation set), `src/brace/exp/methods.py` (every method), `src/brace/v2report/build.py` and
`extension.py` (every table and figure), `logs/dgx/jobs_v2_*.jsonl` (the jobs that actually ran).

---

## 1. The problem being solved

Optimal execution of a sell order (`src/brace/sim/env.py`, `configs/base.yaml` execution section).

| Item | Setting |
|---|---|
| Side | sell (liquidate inventory Q) |
| Order size Q | 0.05 % to 0.3 % of the stock's daily volume, log-uniform (`q_over_v: [0.0005, 0.003]`) |
| Horizon T | 3 or 6 minutes, drawn per episode (`horizons_min: [3, 6]`) |
| Decisions | N = 10, one every T / 10 |
| Action per decision | participation u in {0, 0.5, 1, 1.5, 2, 3} x the TWAP slice Q / N, and placement in {market order, limit at best quote L1, L2, L3}; u = 0 = wait (21 actions) |
| Resting orders | cancelled at the next decision |
| End of horizon | any remaining inventory is sold by a forced market order (every order completes) |
| Fees | 0 (`fee_bps: 0.0`) |
| Cost | implementation shortfall against the arrival price: IS = (Q p0 - sum of fills) / (Q p0), reported in **half-spreads (hs)** = IS / (half a coarse tick) and in bps; positive = cost |
| Measures | mean cost and CVaR95 (mean of the worst 5 % of episodes) |
| Risk budget kappa | a CVaR95 budget given to budget-aware policies as an input; reference value k_ref = 18.58 hs, range 14.86-22.31 hs (`results/prior/kappa_range.json`: CVaR95 of simple schedules on the training-period simulator) |

The registered study evaluates everything **in simulators calibrated to real order books**. Amendment A9 adds a
**replay of the recorded order flow** of the real days (section 10). No order is executed in a real market.

---

## 2. Data

### 2.1 Main data: Nasdaq TotalView-ITCH sample days (`configs/base.yaml` data section)

Books are rebuilt from the raw message feed (`tools/itch_to_lobster.py` in ../../BRACE), 10 levels, trading
09:45-15:45 New York (first and last 15 minutes dropped).

| Split | Days | Used for |
|---|---|---|
| Training | 10 days: 2019-01-30, 03-27, 05-30, 07-30, 08-30, 10-18, 10-30, 12-30, 2020-01-30, 2021-07-13 | calibrating the training simulators; all training and schedule selection |
| Validation | 2021-08-13, 2025-11-28 (early close 13:00) | ES snapshot selection |
| Test | 8-12 December 2025 (5 days) | primary test |
| Later test | 15 May, 18 May, 12 June 2026 (3 days) | primary test, out of time |

Stocks (`docs/stock_roles.json`, drawn with seed 20261118 from a 16-stock universe):

| Role | Stocks |
|---|---|
| Training (12) | AAPL, AMZN, AVGO, CMCSA, CSCO, GOOG, MSFT, NFLX, PEP, PYPL, QCOM, TSLA |
| Held-out (4) | AMD, FB (= META from 2022-06-09, amendment A4), INTC, NVDA - never used for training or selection |
| Untouched (4) | ADBE, COST, MU, SBUX - never used for any choice; evaluation only |

Normalisation (DESIGN.md 2.1): coarse tick and event sizes per day, so one cost unit is about half that day's spread
despite splits and spread changes between 2019 and 2026.

### 2.2 Extra markets, evaluation only (`scripts/v2_market.py`; no policy is trained or selected on them)

| Market | Data | Stocks / assets | Days |
|---|---|---|---|
| Untouched Nasdaq stocks | Nasdaq ITCH | ADBE, COST, MU, SBUX | test and later-test days |
| IEX | IEX DEEP+ | the 16 universe stocks (META for FB) | constants 1-5 Dec 2025; test 8-12 Dec 2025; later 15/18 May, 12 Jun 2026 |
| CHI-X Canada | Nasdaq Canada CHI-X | 21 Canadian stocks (ABX, BAM-A, BCE, BMO, BNS, CM, CNQ, CNR, CP, ENB, FTS, MFC, PPL, RY, SHOP, SLF, SU, T, TD, TRP, XIU) | constants 31 Aug-14 Sep 2020; test 15-30 Sep 2020 (12 days) |
| Crypto | Tardis.dev | BTC, ETH, SOL on Coinbase spot (CB), Binance USD-M futures (BF), Binance spot (BN), Deribit perpetuals (DB) | constants Apr-May 2026; test first day of each month Jun-Nov 2026 |
| LOBSTER 2012 | free LOBSTER sample day | AAPL, AMZN, GOOG, INTC, MSFT | 2012-06-21 (one day, its own constants) |
| Forty more held-out Nasdaq stocks (A9a) | Nasdaq ITCH (the same raw files) | ADI, AMAT, APLD, APP, BKR, CIFR, COIN, CORZ, CRWV, DKNG, DXCM, FISV, FTNT, GILD, HOOD, LRCX, LULU, LYFT, MCHP, MRNA, MRVL, MSTR, NTNX, ON, OPEN, ORLY, PANW, PLTR, RIVN, SHOP, SMCI, SNDK, SOFI, STNE, TMC, TXN, UPST, WBD, WDC, ZS | test and later-test days (constants of each period) |

### 2.3 How much data there is and how much is used (measured 2026-11-19)

Nasdaq ITCH: the 20 raw files (143 GB) are the full-market feed of each day. Only the 20 study stocks are rebuilt into
10-level books (8.4 GB): 400 stock-days, 724.7 million messages, 611.2 million book events in 09:45-15:45
(`data/processed/meta_*.json`, per-day `n_messages`, `n_events`). For the 16 universe stocks:

| Period | Events | Stock-days | Queue-reactive tables use | Neural fits use (first 150,000 events per stock-day) |
|---|---|---|---|---|
| Training (10 days) | 117.1 M | 160 | all | 24.0 M (20 %) |
| Validation (2 days) | 29.9 M | 32 | all | 4.8 M (16 %), validation likelihood |
| Test (5 days) | 220.0 M | 80 | all | 12.0 M (5 %), residual fine-tuning of the test simulator |
| Later test (3 days) | 188.7 M | 48 | all | 7.2 M (4 %), same for the later-test simulator |

The cap (`configs/base.yaml` residual.per_day_cap) bounds fit time; 198 of 200 training stock-days exceed it. The KNN
simulator uses the first 400,000 training events per stock (`sim.knn_max_events`, GPU memory).

| Dataset on disk | Size | Used in v2 |
|---|---|---|
| Nasdaq ITCH, 20 days, full market | 143 GB raw, 8.4 GB rebuilt books | yes: 20 study stocks (20 days); since A9 also 40 more stocks (8 test / later-test days, 320 stock-days; selection from the activity of every listed symbol, sec. 10.1) |
| IEX DEEP+ | 102 GB raw, 151 GB rebuilt books | yes: 16 stocks x 12 days |
| CHI-X Canada | 15 GB raw, 1.8 GB rebuilt books | yes: 21 stocks x 22 days |
| Tardis (Coinbase from 2019-06 monthly; Binance spot / futures, Deribit) | 68 GB + 38 GB | partly: 3 coins x 4 venues, Apr-Nov 2026 first days |
| LOBSTER 2012 sample | 0.6 GB | yes: 5 stocks, 1 day |
| Bybit (888 GB + 95 GB spot), OKX (702 GB, swap 1.5 TB, swap5000 123 GB, spot5000 56 GB, trades 14 GB) | about 3.4 TB | **no** (downloaded by ../../BRACE/scripts/download_crypto2.sh; no experiment reads them) |
| Nasdaq BX and PSX ITCH | 6.4 + 5.3 GB raw | **no** (converted, not used) |
| Hugging Face LOB datasets (incl. LOB-Bench) | 16 GB | **no** |

### 2.4 Where real data enter, and where they do not

| Step | Real data used |
|---|---|
| Simulator calibration | every event of the period for the queue-reactive tables; capped events for the neural parts; per-day price-move variance and mean best-queue size as the targets of the price-move fit (A7 loss) |
| Policy training | none directly: policies act only in training-period simulators (2019-2021 calibration, 12 training stocks) |
| Schedule / snapshot selection | none directly: training simulator (schedules), validation simulator (ES snapshots) |
| Test evaluation | none directly: policies act in simulators calibrated on the test period's own data (tables from all test events, residual fine-tuned on test events) |
| Realism and fit checks | yes: real test days against every simulator family (distances, classifier), held-out log-likelihood |
| Replay evaluation (A9b) | yes: every policy trades against the recorded order flow of the real test / later-test days (Nasdaq, IEX, CHI-X, LOBSTER 2012, the 40 more stocks), all recorded events of each episode window (sec. 10.2) |

Until amendment A9 no policy was run against the recorded order flow; since A9 every policy is (exploratory).

---

## 3. Simulators (`src/brace/sim/factory.py`)

| Family | What it is | Role |
|---|---|---|
| qr | queue-reactive model (Huang, Lehalle & Rosenbaum 2015): event rates depend on queue sizes | training for most learned methods; per-day and market sets |
| qrr | QR plus a bounded neural residual (behaviour prior) | primary test sets ("nominal QR-R"); training for BRACE, a4 family, schedules |
| hawkes, sdhawkes | (state-dependent) Hawkes processes | a4 training ensemble; realism comparison |
| mdqr | mixture-density neural QR | a4 training ensemble; realism comparison |
| gen | generative neural model without the QR part | unseen simulator e5_gen |
| knn | nearest-neighbour replay of real event sequences | unseen simulator e5_knn |
| abm | agent-based model | unseen simulator e5_abm |

Build per period (`src/brace/calib/pipeline.py`, `fit.py`):

| Simulator | Built from |
|---|---|
| Training (`sim_params_train`) | QR tables from all training-period events of the 16 universe stocks; price-move fit; neural residual, generative, MDQR, Hawkes fits on capped events (validation period for validation likelihood); KNN, agent-based model; adversary likelihood budget from a day-level bootstrap of the residual fit (4 resamples) |
| Test, later test (`sim_params_test`, `_oot`) | QR tables from all events of that period; price-move fit started from the training fit; residual fine-tuned on that period's events (80 % fit / 20 % check), starting from the training residual |
| Validation (`sim_params_val`), high volatility (`_hivol`) | QR tables of that period (hivol: the top-quartile realised-volatility 5-minute windows of the test period); training residual |
| Per day (`sim_params_day_<date>`) | QR tables of one test / later-test day |
| Extra markets | QR tables and price-move fit of that market's test days (constants from its earlier days) |
| Forty more stocks (`sim_params_ho40_test`, `_oot`; A9a) | QR tables and price-move fit of each period, as the untouched stocks (family qr) |
| Replay (A9b, `src/brace/replay/replay.py`) | no model: the recorded events of the episode's window; the constants (tick in bps, daily volume, volatility, event rate) of the matching simulator |

The held-out stocks are held out from policy training and selection; their training-period events do enter the
training simulator's neural fits (universe of 16 stocks), which policies only trade on the 12 training stocks.
Calibration per period (training, validation, test, later test, each day of test / later test, high volatility, each
extra market). High-volatility simulator: the top-quartile realised-volatility 5-minute windows of the test split
(`src/brace/calib/pipeline.py`). Calibration quality: every asset's fit loss (price-move variance and mean best-queue
size against the real data) is reported; loss > 1 is flagged (amendment A7, table TX7).

---

## 4. Methods: 63 in 7 groups

Rules (prereg `methods`, amendment A6a): every method keeps the simulator, seeds and budget it had in the earlier BRACE
studies; **no method was tuned for v2**. PPO: 20 iterations x 1,024 environments; evolution: 200,000 episodes.
Schedules: 1 deterministic policy each, chosen on the training simulator. "Core" = the 16 methods of the registered
study (lists t1, t2); the other 47 are the extension (lists t3a, t3b, t3c).

Note on names: "PPO" (`stack`) is the BRACE policy stack - behaviour prior + bounded residual + belief +
history critic + kappa-conditioned CVaR Lagrangian - trained by PPO **without** an adversary. "BRACE" (`brace`) is the
same stack trained **with** the constrained adversary (likelihood + impact + round-trip constraints, CVaR target,
adversary step every 3 PPO iterations; `configs/base.yaml` adversary section).

| Group | Method id (label) | Train sim | Seeds | Core |
|---|---|---|---|---|
| Schedule (14) | twap (TWAP), vwap (VWAP), twap_l1 (TWAP with limit orders) | qrr | 1 | yes |
| | ac_cal (Almgren-Chriss, urgency chosen by mean + CVaR-budget penalty) | qrr | 1 | yes |
| | ac_budget (budget-aware AC: urgency per requested budget) | qrr | 1 | yes |
| | best_expert (best of a fixed expert set) | qrr | 1 | yes |
| | ac_lo (AC, passive child orders) - new in v2 | qrr | 1 | yes |
| | ac_lo_imb (AC, passive + imbalance gate) - new in v2 | qrr | 1 | yes |
| | pov (percentage of volume), cj (Cartea-Jaimungal placement), imb (imbalance placement), ow (Obizhaeva-Wang), a9_kl (KL-robust AC), a9_amb (ambiguity-averse AC) | qrr | 1 | |
| Deep RL (6) | stack (PPO) | qr | 10 | yes |
| | ddqn_place (Double DQN with placement) | qr | 5 | yes |
| | a2c (A2C), lnac (logistic-normal actor-critic), ddqn_mo (Double DQN, market orders) | qr | 5 | |
| | ppo_mv (recurrent PPO, mean-variance) | qrr | 5 | |
| Robust RL (6) | stack_dr (PPO, day-randomised) - new in v2 | qr (one training day per rollout) | 10 | yes |
| | a4 (cross-simulator ensemble {qr, hawkes, sdhawkes, mdqr}, EPOpt) | ensemble | 5 | yes |
| | ppo_dr (recurrent PPO + domain randomisation), a3 (posterior ensemble), rambo (RAMBO-style adversary), mopo (MOPO penalty) | qrr | 5 | |
| Evolution (7) | es (OpenAI-ES on a bounded correction of the behaviour prior) | qr | 5 | yes |
| | cma (separable CMA-ES), cem, ga, ars, snes, a11 (adaptive AC, CMA-ES schedule) | qr | 5 | |
| Hybrid (23) | ppo_es (PPO then OpenAI-ES), ac_cem (AC + CEM correction) | qr | 5 | yes |
| | PPO + {CMA-ES, CEM, GA, ARS, SNES}; A2C + {ES, CMA-ES, CEM, GA, ARS, SNES}; Double DQN + {ES, CMA-ES, CEM, GA, ARS, SNES}; AC + {ES, CMA-ES, GA} | qr | 5 | |
| | a4_es (cross-simulator ensemble + OpenAI-ES) | qrr | 5 | |
| Seed ensemble (2) | ens_a2c_ga, ens_ppo_cma | qr | 1 | |
| BRACE (5) | brace (constrained adversary: likelihood + impact + round-trip) | qrr | 5 | yes |
| | brace_lik (likelihood constraint only), brace_know (impact + round-trip only), brace_mean (adversary on mean cost), brace_es (BRACE + OpenAI-ES) | qrr | 5 | |

Training runs: core 58 (all done), extension 203 (all done).

---

## 5. Evaluation sets (`src/brace/exp/evaluation.py` eval_sets)

All policies are frozen. Within a set every policy sees the same random draws (common random numbers). Episodes per
policy: 2,048 on every v2_* set and per budget level on e8; 1,024 on e5, e9, e13.

| Block | Set | Simulator | Stocks | Task |
|---|---|---|---|---|
| Primary | v2_test | qrr, test period | 12 training | study task (sec. 1) |
| | v2_oot | qrr, later-test period | 12 training | study task |
| | v2_heldout_test + v2_heldout_oot (pooled) | qrr, test / later | 4 held-out | study task |
| Validation | v2_val | qrr, validation | 12 training | study task |
| Per day (16 tasks) | v2_dayT_date, v2_dayH_date (8 days) | qr, that day's tables | training / held-out | study task |
| Unseen simulators | e5_knn, e5_abm, e5_gen | knn, abm, gen (training period) | 12 training | study task |
| Shifts | e9_hivol | qrr, high-volatility windows of the test period | 12 training | study task |
| | e9_horizon | qrr, test | 12 training | 12-minute horizon |
| | e9_size | qrr, test | 12 training | order of 0.6 % of daily volume |
| Perturbations | e13_base, e13_noise0.2, e13_lat50, e13_missing, e13_scale0.8, e13_scale1.2 | qrr, test | 12 training | observation noise, 50-event latency, missing book levels, activity x0.8 / x1.2 |
| Risk budget | e8 | qrr, test | 12 training | 10 budget levels from 14.86 to 22.31 hs |
| Markets | v2_untouched_test / _oot, v2_iex_test / _oot, v2_chix_test, v2_crypto_test | qr, that market | see 2.2 | study task |
| Standard benchmark 1: NFK 2006 grid | v2_nfk_5k_2m, _5k_8m, _10k_2m, _10k_8m | qrr, test | AMZN, NVDA, QCOM | 5,000 / 10,000 shares x 2 / 8 min (Nevmyvaka, Feng & Kearns, ICML 2006; they used 4 or 8 decisions, here N = 10) |
| Standard benchmark 2: LOBSTER 2012 | v2_lob12 + 4 cells (same grid) | qr, 2012-06-21 | AAPL, AMZN, GOOG, INTC, MSFT | study task mix, and the share / horizon grid |
| Forty more held-out stocks (A9a) | v2_ho40_test, v2_ho40_oot | qr, that period | the 40 stocks of 2.2 | study task |
| Replay of the recorded order flow (A9b) | rp_test, rp_oot, rp_heldout_test + rp_heldout_oot, rp_untouched_test / _oot, rp_ho40_test / _oot, rp_iex_test / _oot, rp_chix_test, rp_lob12 | recorded events of the real days (sec. 10.2) | as the matching simulator set | study task |

Coverage: core lists ev_dgx (288 jobs) and ev_cl (48) put the 16 core methods on primary, validation, per-day, unseen,
shift and market sets, 12 of them on the perturbation sets and 5 (stack, stack_dr, es, ppo_es, ac_budget) on the
risk-budget set. Extension lists ev3 (1,293) and ev3m (321) put the 47 extension methods on all of these, all 63 on the
NFK and LOBSTER benchmarks, and brace, a4, ddqn_place, ac_cem on the perturbation and risk-budget sets (A6c). Final
coverage: perturbations 63 methods; risk budget 48 (the 13 fixed schedules without a budget input and the 2 seed
ensembles are not on it). A9 lists: ev4 (all 63 methods on the 40-stock simulators, 66 jobs, DGX) and the replay
lists (all 63 methods on every replay set; 2,048 episodes per policy and set; section 10.4).

---

## 6. Hypotheses and statistics (`configs/v2_prereg.yaml`, written before any v2 run)

Primary sets: test, later test, held-out (pooled). Measures: mean cost and CVaR95. Holm correction within each
hypothesis.

| Id | Claim | Comparison | Unit and test | Supported if |
|---|---|---|---|---|
| H_DR | day-randomised PPO is cheaper than PPO | stack_dr - stack, 2 measures x 3 settings (6) | 10 seeds per group; percentile bootstrap (10,000), Welch t | better (CI below 0, Holm p < 0.05) on >= 3 of 6 and not worse (CI upper end < +0.10 hs) on the others |
| H8 | AC with passive orders + imbalance gate is cheaper than AC, more so on more active stocks | ac_lo_imb - ac_cal (6) | paired episode bootstrap on common random numbers, Wilcoxon signed-rank | as H_DR; activity part: Spearman rho > 0 across stocks with CI above 0 |
| R1 | (replication) calibrated AC is cheaper than PPO | ac_cal - stack (6) | interval over PPO seeds | reported as better / worse / inconclusive |
| R2 | (original BRACE claim) constrained-adversary training transfers better than PPO | brace - stack mean cost on e5_knn, e5_abm, e5_gen, held-out (4) | seed level, Holm over 4 | reported as better / worse / inconclusive |

Descriptive (no hypothesis): every method on every set; day-level analysis (16 tasks, interquartile mean of
normalised cost, stratified bootstrap, probability of improvement, performance profiles; Agarwal et al. 2021);
hierarchical day x seed bootstrap; risk-budget control (share of budget levels where the 95 % upper bound of realised
CVaR95 stays within the budget); simulator realism (Wasserstein-1 / KS distances and a real-vs-simulated classifier,
LOB-Bench / Get Real style); compute per method.

Extension summary (amendment A8, descriptive): 24 benchmark sets (3 primary, 4 NFK, 5 LOBSTER, 3 unseen, 3 shifts,
6 markets). Per set: seed-mean of per-seed mean cost and of per-seed CVaR95; rank 1 = cheapest. Average rank per
method, Friedman test and Nemenyi critical difference at 5 % (Demsar 2006), over methods with all 24 sets. BRACE
position: method `brace` only (variants shown, never substituted), its ranks, the cheapest method per set, and
brace - ac_cal and brace - stack with 95 % seed-bootstrap intervals. Perturbation and per-day sets are tabulated, not
ranked.

Reporting rule: every comparison is reported, favourable or not. Amendments A1-A8 were all made before any v2
evaluation ran; none changes a hypothesis, comparison, test or selection rule.

A9 analysis (exploratory, written after the core results; `src/brace/v2report/a9.py`, tables TA0-TA4, figure FA1): per
replay / 40-stock set the seed-mean of per-seed mean cost and CVaR95, ranks, the cheapest method; average rank over the
replay sets; position of `brace` (brace - ac_cal, brace - stack, 95 % seed-bootstrap intervals); for every method the
replay-minus-simulator difference on each matching pair of sets, with 95 % seed-bootstrap intervals. No p-values.

---

## 7. What this design can show, and what it cannot

| Claim you may want to make | Evidence in this design | Strength |
|---|---|---|
| "BRACE transfers better than PPO" | R2 (registered) | confirmatory; current result: inconclusive on all 4 sets, BRACE numerically higher cost on all 4 |
| "BRACE is the best method" | A8 average ranks and Friedman / Nemenyi | descriptive only (sets share policies and simulators; no registered test of "best") |
| "Method X beats AC / PPO" | H8, R1, T3b (PPO then ES vs PPO), day-level IQM | H8 and R1 registered; others descriptive |
| "Results hold on real markets" | untouched, IEX, CHI-X, crypto, LOBSTER sets | simulators calibrated to those markets, not live trading; crypto descriptive only (A7) |
| "Results hold on the real order flow" | A9b replay sets (Nasdaq test / later, held-out, untouched, 40 more stocks, IEX, CHI-X, LOBSTER 2012) | exploratory (after the core results); recorded flow without market reaction to the policy's orders (sec. 10.2) |
| "Method X transfers to stocks it never saw" | 4 held-out (registered R2), 4 untouched, 40 more stocks (A9a, simulator and replay) | R2 registered on 4 stocks; the 40-stock comparison is exploratory |
| "The simulators are realistic for execution" | replay minus simulator per method (A9c), realism distances, check (iii) | descriptive |
| "Results hold on standard benchmarks" | NFK 2006 grid, LOBSTER 2012 | the tasks of those papers on this study's simulators; not their data or their exact decision counts |

---

## 8. Points to verify (known issues and design choices)

1. **R2 changes two things at once.** PPO (`stack`) is trained on the qr simulator; BRACE on qrr with the adversary
   (as in the earlier studies). The difference measures adversary + training simulator, not the adversary alone.
2. **Risk budget is infeasible on the test period.** The budget range (14.9-22.3 hs) is the CVaR95 of simple schedules
   on the 2019-2021 training simulator; on the December 2025 test simulator every method's CVaR95 is 53-71 hs, so no
   method meets any level, and the learned policies' CVaR hardly changes with the budget input. The same k_ref enters
   the selection objective of ac_cal and best_expert.
3. **Training and test periods differ strongly.** Costs on the training-period and unseen simulators are about 2-5 hs;
   on the primary test sets about 7-19 hs (test 7-14, later test 8-10, held-out stocks 15-19).
4. **Schedules have one policy each.** Their intervals reflect episodes, not training seeds; AC, budget-aware AC and
   best single expert gave identical results, as did TWAP and VWAP.
5. **Simulator realism.** A classifier tells real from simulated data apart almost perfectly for every family (AUC
   1.00, KNN 0.92); several assets have calibration loss > 1 (crypto 10 of 12; IEX 4 of 16; test period NVDA, PEP).
6. **NFK grid at N = 10 decisions** rather than the original 4 or 8; on the test-period simulators, not 2004-era data.
7. **Amendments were made by the analyst without co-author sign-off** (A1, the user's decision); the co-authors
   review afterwards.
8. **Data fix A4:** FB read as META from 2022-06-09; affects test / later-test FB results (held-out group).
9. **All extension comparisons are descriptive.** Only H_DR, H8, R1, R2 are registered tests.
10. **Replay (A9b) is exploratory and has known limits.** It was added after the core results were seen. The
    recorded market does not react to the policy's orders (no persistent impact; reasonable for orders of 0.05-0.3 %
    of daily volume, but it favours aggressive trading); it uses the study's coarse book (3 levels, coarse ticks); the
    policy's queue position follows the simulators' rule; hidden liquidity is ignored; an order whose price leaves the
    3-level window unfilled is dropped (simulator rule). Nevmyvaka, Feng & Kearns (2006) evaluated on historical
    replay; the NFK grid here is on simulators, the replay sets use the study's own task.
11. **Some downloaded data is still unused** (sec. 2.3): about 3.4 TB of Bybit / OKX books, Nasdaq BX / PSX, the
    Hugging Face LOB sets, most of the Coinbase history, ITCH stocks outside the 60 now used, and about 80 % of the
    training-period events in the neural fits.
12. **The 40 more stocks (A9a) are simulated with the plain queue-reactive model (family qr)**, like the untouched
    stocks and the other markets, not with the test-period QR-R simulator of the primary sets (its neural residual is
    fitted per stock). Their numbers compare with the untouched / market sets, not directly with the primary sets.
13. **The 40 stocks were chosen by activity** (most visible executions on 2025-11-28 among Nasdaq Global Select common
    stocks over 5 USD), so they are busier and more volatile on average than a random draw (e.g. CIFR, PLTR, MSTR,
    COIN, HOOD); results describe active large-cap and mid-cap Nasdaq stocks.

---

## 9. Where to find things

| What | Where |
|---|---|
| Results (tables, figures, text) | `results/v2/RESULTS.md`, `results/v2/tables/`, `results/v2/figures/`, `results/v2/numbers.json` |
| Episode-level records (source of truth) | `results/episodes/<set>/<run_id>.parquet` |
| Policies | `checkpoints/policies/` |
| Run log and incidents | `docs/PROGRESS.md` |
| Literature behind each change | `docs/LITERATURE.md` |
| Job lists that ran | `logs/dgx/jobs_v2_{t1,t2,t3a,t3b,t3c,sp,ev_dgx,ev_cl,ev3,ev3m}.jsonl`; A9: `logs/jobs_v2_{ev4,ev5c,ev5g,ev5,ev5hc,ev5hg,ev5h}.jsonl` |
| A9 rules and fingerprints | `configs/v2_prereg.yaml` (amendment A9), `logs/prereg_A9.sha256` |
| A9 stock selection | `tools/itch_symstats.c`, `scripts/a9_symstats.sh`, `scripts/a9_select_ho40.py`, `markets/ho40/selection.csv`, `markets/ho40/data/symstats/` |
| A9 data and simulators | `scripts/a9_itch_convert.sh`, `scripts/v2_market.py` (market ho40; modes fitpart / fitmerge), `markets/ho40/`, `scripts/a9_ho40_finish.sh` |
| A9 replay | `src/brace/replay/replay.py`, `src/brace/replay/checks.py`, `scripts/a9_replay_checks.py`, `scripts/a9_cpu_vs_gpu.py`, `scripts/a9_build_windows.sbatch`, `scripts/a9_cpu_worker.sbatch`; check results `results/v2/a9/` |
| A9 report | `src/brace/v2report/a9.py` (tables TA0-TA4, figure FA1; `results/v2/A9.md`) |

---

## 10. Amendment A9: forty more held-out stocks (option 2) and replay of the recorded order flow (option 1)

Requested by the user on 2026-11-19 after the core results; written into `configs/v2_prereg.yaml` at 07:06 (sha256 in
`logs/prereg_A9.sha256`) before any A9 step ran, with one clarification at 07:23 before the stock selection was computed
(other share classes of a study company excluded: GOOGL). **Exploratory, not confirmatory**: no new hypothesis, no
p-values, every one of the 63 methods treated identically, policies frozen (no retraining, no tuning), every number
reported whatever it shows.

### 10.1 Option 2: forty more held-out stocks (A9a)

Purpose: the registered transfer test (R2) rests on 4 held-out stocks; forty more stocks, never used for training or
selection, give a much wider test of transfer to unseen stocks.

| Step | What was done | Where |
|---|---|---|
| Selection rule (fixed before computing it) | Nasdaq ITCH stock directory of 2025-11-28: market category Q (Global Select), issue classification C (common stock), not an ETP, live; last visible trade price >= 5 USD; ranked by visible executions (ITCH E + C messages) on 2025-11-28, ties by symbol; the 40 highest-ranked symbols not among the 20 study stocks (META = FB, GOOGL excluded) with >= 1 visible execution on each of the 8 test / later-test days | `scripts/a9_select_ho40.py` |
| Activity counts | one pass over the full raw feed of the selection day and of the 8 days (every listed symbol) | `tools/itch_symstats.c`, `markets/ho40/data/symstats/` |
| Outcome | 983 eligible symbols; ranks 1-40 all trade on all 8 days (none skipped): ADI, AMAT, APLD, APP, BKR, CIFR, COIN, CORZ, CRWV, DKNG, DXCM, FISV, FTNT, GILD, HOOD, LRCX, LULU, LYFT, MCHP, MRNA, MRVL, MSTR, NTNX, ON, OPEN, ORLY, PANW, PLTR, RIVN, SHOP, SMCI, SNDK, SOFI, STNE, TMC, TXN, UPST, WBD, WDC, ZS | `markets/ho40/selection.csv`, `configs/base.yaml` v2_markets.ho40 |
| Books | 10-level books rebuilt from the raw ITCH files with the study's unchanged tools (itch_filter, itch_to_lobster), 40 stocks x 8 days = 320 stock-days | `scripts/a9_itch_convert.sh`, `markets/ho40/data/lobster/` |
| Events | the v2 event builder with per-day normalisation, as for every study stock | `scripts/v2_market.py data ho40`, `markets/ho40/data/processed/events_*.parquet` |
| Simulators | queue-reactive tables of each period (test, later test) and the price-move fit of each period (same function and settings as every other market; the per-stock fits run in 3 parallel groups and are merged) | `scripts/v2_market.py tables / fitpart / fitmerge / fit ho40` -> `data/processed/sim_params_ho40_{test,oot}.pt`; fit losses in `markets/ho40/results/calibration/` (reported in TX7 with the A7 flag rule) |
| Evaluation sets | v2_ho40_test, v2_ho40_oot (family qr, 2,048 episodes per policy, study task, common random numbers) and their replay sets rp_ho40_test, rp_ho40_oot (10.2) | `src/brace/exp/evaluation.py` |
| Runs | all 63 methods (261 trained policies): list ev4 on the DGX (66 jobs); replay lists ev5hc -> ev5hg -> ev5h on cluster CPU nodes | |

### 10.2 Option 1: replay of the recorded order flow (A9b)

Purpose: test every policy on what actually happened in the market on the test days, instead of on a simulator built
from those days; and measure how much the simulators' costs differ from the replayed ones (simulator realism).

How it works (`src/brace/replay/replay.py`): the background order flow of an episode is the **recorded event sequence
of a real day**, in the representation the simulators are calibrated on (coarse ticks, 3 levels a side, sizes in the
day's average event size). The policy sees exactly the same observation and has exactly the same actions as in the
simulators; only the source of the other traders' events changes.

| Rule | Replay |
|---|---|
| Other traders' events | every recorded event of the window, in order, with its real time stamp |
| Book after each event | set to the recorded state (plus the policy's own resting volume at its level) |
| Price | the recorded reference price (the simulators' random price moves are off) |
| Policy's market orders | fill against the queues present at that moment (walking the levels; beyond the 3-level window at one level past it); the book is then restored: **no persistent price impact** |
| Policy's limit order | joins the back of the recorded queue; recorded cancellations at its level hit the volume ahead with probability ahead / queue (the simulators' rule); recorded market buys at its level fill the volume ahead first, then the order; if the price moves so that the order leaves the 3-level window unfilled, it is dropped (simulator rule) |
| Not modelled | hidden liquidity (hidden executions change nothing visible); reaction of other traders to the policy |
| End of horizon | forced market order for the remaining inventory, as in the simulators |
| Constants | tick in bps, daily volume, volatility, event rate of the matching simulator (they scale the order size and the observation) |
| Episodes | stock round-robin over the set, day uniform among the set's days, decision start uniform in the day's 09:45-15:45 window (20 s replayed before the first decision, the horizon after it); horizon and order size from the study's draws; 2,048 episodes per policy and set; the same episodes for every policy (cached per set in `results/replay_windows/`) |
| Device | every replay result is computed on CPU (cluster nodes, `BRACE_DEVICE=cpu`); the same code on GPU gives identical results for market-order and evolution-corrected policies and agrees to about 0.02 hs on average for neural PPO / BRACE policies (near-tied greedy decisions flip with CPU vs GPU arithmetic; `results/v2/a9/cpu_vs_gpu.json`), so devices are never mixed |

Replay sets and the simulator set each is compared with:

| Replay set | Days | Stocks | Matching simulator set |
|---|---|---|---|
| rp_test | 5 test days | 12 training | v2_test |
| rp_oot | 3 later-test days | 12 training | v2_oot |
| rp_heldout_test + rp_heldout_oot | test / later | 4 held-out | v2_heldout_test + v2_heldout_oot |
| rp_untouched_test / _oot | test / later | 4 untouched | v2_untouched_test / _oot |
| rp_ho40_test / _oot | test / later | the 40 stocks of 10.1 | v2_ho40_test / _oot |
| rp_iex_test / _oot | test / later (IEX) | 16 universe stocks | v2_iex_test / _oot |
| rp_chix_test | 12 CHI-X test days (Sep 2020) | 21 Canadian stocks | v2_chix_test |
| rp_lob12 | 2012-06-21 | 5 LOBSTER stocks | v2_lob12 |

Crypto is not replayed (small-tick venues, amendment A7).

### 10.3 Checks of the replay (required by A9 before any policy was replayed)

Run on 64 episodes of every replay set with all of its stocks (`src/brace/replay/checks.py`, results
`results/v2/a9/replay_checks_check_<set>.json`, table TA0); the replay evaluations stayed closed (gate list ev5g,
marker `logs/A9_REPLAY_CHECKED`) until every check passed.

| Check | Criterion | Result (10 sets, 2026-11-19) |
|---|---|---|
| (i) replayed book = recorded book after every event (no order of the policy) | 0 mismatches | 0 mismatches on every set (252,351 to 5,329,102 events per set) |
| (ii) market-order TWAP cost in the replay = direct computation from the recorded states | max difference < 0.001 hs | max 1.2e-5 hs |
| (iii) diagnostic: share of recorded events the simulator's own event rule reproduces from the recorded state (no price move) | reported only | 0.63 (untouched, later) to 1.00 (CHI-X); 0.95 test, 0.85 later test, 0.97 / 0.94 held-out, 0.72 / 0.63 untouched, 1.00 / 0.99 IEX, 0.76 LOBSTER 2012 |
| (iv) internal: CUDA-graph replay = step-by-step replay | max difference < 1e-4 hs | 0 on every set (also with limit orders) |
| (v) internal: CPU replay = GPU replay | reported | identical for TWAP and PPO then ES; mean difference about 0.02 hs for neural PPO / BRACE (above) |

The checks of the forty stocks' replay sets (rp_ho40_test / _oot) run the same way before their evaluation (lists
ev5hc -> ev5hg, marker `logs/A9_REPLAY_CHECKED_HO40`). They ran on CPU (2026-11-19 11:43), where all of their
evaluations run too. Check (iv) does not apply there: it compares the GPU's CUDA-graph mode with the step-by-step
replay, and the CPU has no graph mode, so every CPU evaluation is the step-by-step replay that (i) and (ii) test.
Results: (i) 0 mismatches (547,495 / 772,300 events), (ii) max 2.5e-6 / 4.5e-6 hs, (iii) 0.926 / 0.877. Both pass.

### 10.4 Analysis (A9c, descriptive) and what it can show

Per set: seed-mean of per-seed mean cost and CVaR95, ranks, the cheapest method; average rank over the replay sets for
methods with all of them; position of `brace` (brace - ac_cal, brace - stack with 95 % seed-bootstrap intervals);
replay minus simulator for every method and matching pair with 95 % seed-bootstrap intervals (`src/brace/v2report/a9.py`:
TA0 checks, TA1 every method, TA2 BRACE position, TA3 / TA4 replay minus simulator, FA1 replay vs simulator cost).

- Option 2 shows whether a method's advantage holds on 40 more stocks it never saw (simulator and replay).
- Option 1 shows each method's cost on the real recorded order flow, and the simulator bias per method (does a
  simulator flatter some methods more than others?). TWAP, 2,048 episodes on both sides (2026-11-19 12:00): test
  3.44 (replay) vs 14.24 hs (simulator), later test 2.50 vs 8.06, untouched 2.30 vs 6.92, IEX 3.48 / 3.40 vs
  3.42 / 4.11, CHI-X 1.38 vs 1.07. The Nasdaq gap is concentrated in a few stocks of the test-period simulator (TWAP,
  simulator vs replay: NFLX 45.9 vs 5.3, TSLA 34.0 vs 6.7, AVGO 25.7 vs 5.2, MSFT 16.0 vs 4.0; CMCSA, GOOG, QCOM,
  PYPL within about 3 hs). The same family on the validation days gives 2.63 hs; the other families (training period:
  KNN 3.20, agent-based 4.13, generative 2.89) are in the replay's range; A7 had flagged NFLX, PEP and CSCO on test
  days. This points to the test-period calibration of some stocks rather than to simulators in general. It also bears
  on the core results, which were evaluated on these simulators (to be diagnosed and reported).
- Neither is a registered test; both are reported as exploratory, with the limits of 8.10, 8.12 and 8.13.

Results (2026-11-19 21:44; all 3,132 replay evaluations: 11 replay sets x 261 policies + the forty stocks' sets;
`results/v2/A9.md`, tables TA0-TA4, figure FA1). Costs in hs, averages over the eleven replay sets:

- Checks: all twelve sets pass (TA0).
- Mean cost on the replay: the simple schedules are cheapest. MOPO penalty (A5) 2.61 (average rank 11.4 of 63), TWAP
  = VWAP = ambiguity-averse AC 2.62 (12.2), Almgren-Chriss 2.64 (13.6). All 63 methods lie between 2.61 and 3.76.
  TWAP, VWAP and ambiguity-averse AC give identical numbers on every set, on the simulators as well: on this task's
  action grid they send the same child orders.
- CVaR95 on the replay: the deep-RL + evolution hybrids are lowest. Seed ensemble A2C + GA 16.54 (average rank 6.2),
  PPO + SNES (7.5), A2C + CEM (7.7), PPO + ARS (7.8), recurrent PPO (8.2), against TWAP 24.31 (49.3) and AC 22.82
  (42.7). Cheapest on average and safest in the tail are different methods.
- BRACE (`brace`): average rank 41.2 (mean) and 43.0 (CVaR95) on the replay. BRACE - AC is +0.57 to +0.92 on the
  nine Nasdaq and IEX replay sets (every interval above 0), +0.02 [-0.03, +0.07] on CHI-X and +0.12 [-0.03, +0.30] on
  LOBSTER 2012. BRACE - PPO is +0.20 to +0.51, with the interval above 0 on 10 of the 11 sets (CHI-X +0.03
  [-0.02, +0.09]) (TA2).
- Double DQN (market orders) is the best method on the simulators (average rank 9.8 over the 24 extension sets, 11.8
  on the sets matching the replay) but 38.7 (mean) and 60.4 (CVaR95) on the replay.
- Forty stocks (option 2): on their simulators BRACE ranks 60 / 63 (test) and 59 / 63 (later); the cheapest is Double
  DQN (market orders) at 4.87 / 5.69. On their replay the cheapest are TWAP / ambiguity-averse AC at 1.99 and MOPO at
  1.94.
- Replay minus simulator (TA3 / TA4):
  - Negative for every method on all seven Nasdaq pairs. Median over methods: test -8.95, later test -5.75,
    held-out -11.56, untouched -3.83 / -3.67, forty stocks -2.98 / -3.51.
  - Close to 0 on IEX (medians -0.43 / -0.21), CHI-X (+0.06) and LOBSTER 2012 (-0.33).
  - The exception is the limit-order schedules: TWAP with limit orders is -23.5 / -21.6 on IEX and -5.1 on CHI-X.
- Rank agreement between simulator and replay. This analysis is exploratory and was added after the A9 tables
  (`scripts/a9_cvar_summary.py`, TA5, `results/v2/numbers_a9_ranks.json`). Spearman correlation over the 63 methods
  per matching pair:
  - CVaR95: 0.78 to 0.96 on all 11 pairs.
  - Mean cost: -0.79 to +0.84. It is negative on test (-0.64), held-out (-0.79), untouched later (-0.53) and
    LOBSTER 2012 (-0.21), and CHI-X is 0.00.

  The simulators order the methods' tail risk as the real flow does, but not their average cost. Between methods, the
  mean costs differ by about 1 hs on the replay, which is small next to the simulator-replay gaps.

### 10.5 Where it ran and status (2026-11-19 21:44: complete)

| Part | Where | Status |
|---|---|---|
| Selection, books, events, tables (40 stocks) | cluster CPU nodes | done |
| Price-move fit (40 stocks, 6 parallel groups) | DGX small slice (job 9316) | done 09:47; simulators saved |
| 40-stock simulator evaluations (ev4, 66 jobs) | DGX jobs 9356 and 9316 | done (66 / 66) |
| Replay checks (10 sets + 2 forty-stock sets) | DGX (10), cluster CPU (2) | done, all pass |
| Replay evaluations (ev5: 10 sets x 261 policies, 170 jobs) | cluster CPU workers | done 21:38 (170 / 170) |
| 40-stock replay (ev5h, 34 jobs) | the same CPU workers | done (34 / 34) |
| Report | `python -m brace.v2report.a9` -> results/v2/A9.md (sbatch 155824) | done 21:44 |

The last replay jobs were delayed by dead runners (13:35), a node without AVX (n91), a worker killed on a node short
of memory (n176) and an overloaded node (n177). The remaining policies were moved or split into single-policy jobs.
Every policy is evaluated with the same draws wherever it runs, and every file is written atomically, so this changed
no result (docs/PROGRESS.md, 15:10-21:40).

At 10:14 the /wd file system briefly failed on some cluster nodes ("Permission denied" and "Transport endpoint is not
connected"). The jobs running at that moment stopped, and 15 of the 30 workers left the list. Every policy already
evaluated had been saved (one file per policy), so a rerun only repeats the policy that was in progress. At 11:35 the
dead claims were released, 12 more runners were started in the idle allocations, and 16 more workers were submitted.
The worker script now restarts a runner that dies on such an error. No result was changed or dropped.

---

## 11. Amendment A10: BRACE's adversary isolated, perturbation intervals, ablation, fills (exploratory)

Written on 2026-11-20 at 08:30, after every earlier result had been seen, for a paper about BRACE
(`configs/v2_prereg.yaml` A10; sha256 and time in `logs/prereg_A10.sha256`). It is exploratory. The registered
verdicts stay as they are, there are no p-values, and none of the 63 trained policies is retrained or tuned.

| Part | What | Why |
|---|---|---|
| (a) | New runs `stack@qrr_s0..s4`: the BRACE policy stack trained by PPO on BRACE's training simulator (QR-R) without the adversary. Same configuration, iterations, environments, network and seeds 0-4 as `brace`, no overrides. Evaluated on all 63 sets that `brace` was evaluated on (51 simulator sets incl. the risk-budget grid, 12 replay sets), with the same episodes | R2 changed two things at once (sec. 8, point 1). `brace - stack@qrr` isolates the adversary, `stack@qrr - stack` the training simulator |
| (b) | `brace - stack`, `brace - ac_cal` and `brace - stack@qrr` on the six perturbation sets, with 95 % seed-bootstrap intervals | The perturbation table had no intervals |
| (c) | Each BRACE variant (`brace_lik`, `brace_know`, `brace_mean`, `brace_es`, `stack@qrr`) minus `brace` on every set, with counts per block | Which component goes with the stress gains and which with the venue losses |
| (d) | A re-run of fixed policies on fixed sets that also records how each order was executed (own market orders, limit orders, forced final order) and the limit fill rate. It must reproduce the stored costs exactly | Whether BRACE's IEX / CHI-X losses go with its use of limit orders |

Implementation: `src/brace/exp/a10.py` (job lists, `fills_job`), `src/brace/v2report/a10.py` (report:
`results/v2/A10.md`, tables TB1-TB5). `stack@qrr` is kept out of every published table:
`brace.v2report.build.load` skips its files, and only the A10 report loads them. Hardware rule as before: simulator
sets on DGX B200 / GTX 1080 Ti GPUs, where evaluation is bit-identical; replay on cluster CPU nodes.
Training hardware for `stack@qrr` is whichever GPU frees first. That changes no setting, but the numbers are not
bit-identical to a run on another GPU type.

Status (2026-11-20 11:15): complete. All 146 jobs finished by 10:42 with no failures. `stack@qrr` was trained
on a DGX B200 1g.45gb MIG slice; BRACE was trained on a full B200. Both are the same GPU model, with the same settings.
Simulator sets ran on the DGX and replay sets on cluster CPUs. Report: `results/v2/A10.md`, `results/v2/numbers_a10.json`.

Results (exploratory; 61 sets in the per-block counts):

(a) BRACE minus PPO on BRACE's simulator, which isolates the adversary:
- CVaR95: BRACE is better on 38 sets, worse on 1, unclear on 22.
- Mean: BRACE is better on 21, worse on 24, unclear on 16.
- BRACE is better on the mean on:
  - perturbations, 6/6;
  - primary test (−1.12 hs);
  - held-out stocks (−2.90);
  - high volatility (−2.20);
  - larger order (−2.45).
- BRACE is worse on the mean on:
  - the three unseen simulators (+0.30 to +0.73);
  - IEX (+7.5 / +6.6);
  - CHI-X (+1.7);
  - 9 of 11 replay sets (+0.5 to +1.0).
- PPO on BRACE's simulator minus PPO (the training simulator alone):
  - worse on the mean on primary and stress sets;
  - better on unseen, venue and replay sets;
  - worse on CVaR95 almost everywhere.
- R2 stays as registered.

(b) Perturbations: BRACE minus the new PPO is below 0 on all six perturbation sets (−0.60 to −1.78 hs).

(c) Ablation:
- The likelihood-only and impact-only variants match BRACE on almost every set.
- The adversary-on-mean variant is cheaper than BRACE on the mean on 37 sets and costlier on 11. Its costlier sets are perturbations (5), primary (2), shifts (2) and other (2).

(d) Fill check and fill diagnostics:
- Fill check: 535 of 540 re-run files are identical to the stored costs. The other 5 (`brace_es` on `rp_test`) differ by at most 7.6e-6 hs per episode. Their stored copies came from node n45; a test on n45 is queued (job 157999).
- Pre-specified question: limit-order share shows no relation to cost minus AC (Spearman −0.02 [−0.19, +0.16]).
- Post hoc: BRACE's limit fill rate is 0.46–0.61 on the four sets where it beats AC. On IEX (simulator) and the replay sets it is 0.09–0.26; there BRACE loses by +0.02 to +6.96 hs. On untouched stocks and LOBSTER it loses slightly (+0.51 / +0.10 hs) with fill rate 0.64–0.65. It leaves 19–48 % of the order for the forced final order on every set.
