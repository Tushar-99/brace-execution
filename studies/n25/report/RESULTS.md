# Nasdaq 2025 study: results

Scope: Nasdaq order-by-order data rebuilt from the exchange's public sample days. Training on 8-10 December 2025, validation on 11 December, test on 12 December; later-months test on 15 and 18 May and 12 June 2026. Training stocks INTC, AAPL, GOOG; held-out stocks MSFT, AMZN. Costs are implementation shortfall in half-spreads (hs, lower is better); tail risk is the mean of the worst 5% of orders. The unit of inference is the training seed. Test rules were fixed before training (BRACE_N25/configs/n25_prereg.yaml, 4 dated amendments, all before evaluation).

## Headline

**The registered headline claim is not supported as stated.** The hybrid is clearly better than PPO on 1 of 6 registered comparisons, not worse on 6, and clearly worse on 0 (rule: better on at least 3 and not worse on the rest).

**Table 1. Hybrid against PPO (registered comparisons).**

| Setting | Measure | Hybrid (PPO, then evolution) (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.78 | 11.37 | −0.60 [−1.08, −0.22] | 0.078 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 32.26 | 34.28 | −2.02 [−3.75, −0.66] | 0.078 | No clear difference |
| Later months (May-June 2026) | mean cost | 18.63 | 19.84 | −1.21 [−2.07, −0.54] | 0.078 | No clear difference |
| Later months (May-June 2026) | CVaR | 55.28 | 59.26 | −3.98 [−6.34, −2.05] | 0.029 | Better |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.79 | 15.57 | −0.78 [−1.32, −0.34] | 0.078 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 40.13 | 42.31 | −2.17 [−3.83, −0.82] | 0.078 | No clear difference |

## All methods

Lowest average cost on the test day: Almgren-Chriss (10.75 hs); TWAP: 15.08 hs.

**Table 2. Average cost and tail risk (hs), mean over seeds [95% bootstrap interval].**

| Method | Seeds | Test day (12 Dec 2025): cost | Test day (12 Dec 2025): tail risk | Later months (May-June 2026): cost | Later months (May-June 2026): tail risk | Held-out stocks (MSFT, AMZN): cost | Held-out stocks (MSFT, AMZN): tail risk |
|---|---|---|---|---|---|---|---|
| Hybrid (PPO, then evolution) | 10 | 10.78 [10.72, 10.84] | 32.26 [31.90, 32.61] | 18.63 [18.50, 18.81] | 55.28 [54.48, 56.10] | 14.79 [14.72, 14.87] | 40.13 [39.75, 40.66] |
| PPO | 10 | 11.37 [11.01, 11.86] | 34.28 [32.98, 36.00] | 19.84 [19.19, 20.71] | 59.26 [57.51, 61.52] | 15.57 [15.14, 16.12] | 42.31 [41.05, 43.90] |
| Evolution strategies | 10 | 10.84 [10.81, 10.86] | 32.53 [32.32, 32.75] | 18.69 [18.61, 18.78] | 56.46 [56.00, 56.91] | 14.83 [14.77, 14.89] | 40.25 [40.03, 40.47] |
| PPO, matched compute | 5 | 10.85 [10.78, 10.92] | 32.56 [32.31, 32.81] | 18.88 [18.63, 19.19] | 55.66 [55.03, 56.43] | 14.92 [14.78, 15.11] | 40.38 [39.94, 40.83] |
| PPO, residual simulator | 5 | 10.87 [10.83, 10.91] | 32.58 [32.36, 32.80] | 18.88 [18.73, 19.01] | 57.10 [56.85, 57.33] | 14.99 [14.82, 15.17] | 40.68 [40.16, 41.27] |
| Adversarial BRACE | 5 | 11.80 [10.48, 14.37] | 34.52 [30.00, 42.78] | 20.37 [18.22, 24.53] | 61.14 [53.15, 76.57] | 15.68 [14.50, 17.97] | 42.24 [38.13, 49.90] |
| Cross-simulator ensemble | 5 | 10.91 [10.84, 10.99] | 32.70 [32.39, 33.04] | 18.85 [18.61, 19.22] | 56.19 [55.85, 56.40] | 14.96 [14.82, 15.14] | 40.24 [40.18, 40.33] |
| Logistic-normal actor-critic | 5 | 19.19 [18.44, 19.95] | 55.67 [51.88, 59.47] | 36.66 [35.03, 37.79] | 121.12 [112.61, 129.17] | 23.14 [22.52, 23.75] | 68.37 [64.58, 72.75] |
| TWAP | 1 | 15.08 | 45.85 | 27.18 | 86.67 | 19.46 | 53.45 |
| TWAP with limit orders | 1 | 23.01 | 51.70 | 43.11 | 128.90 | 23.99 | 67.91 |
| VWAP | 1 | 15.49 | 46.71 | 27.18 | 86.67 | 19.46 | 53.45 |
| Almgren-Chriss | 1 | 10.75 | 30.27 | 18.59 | 53.80 | 14.65 | 38.61 |
| Best single expert | 1 | 11.21 | 31.13 | 19.39 | 55.76 | 14.98 | 39.34 |

![Average cost against tail risk on the test day](figures/fig1_cost_vs_tail_risk.png)

## Is the combination better than its parts, and is it more than extra compute?

**Hybrid against evolution strategies alone:** better on 0 of 6, not worse on 3, worse on 0.

| Setting | Measure | Hybrid (PPO, then evolution) (hs) | Evolution strategies (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.78 | 10.84 | −0.06 [−0.12, 0.01] | 0.59 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 32.26 | 32.53 | −0.28 [−0.69, 0.13] | 0.94 | Inconclusive |
| Later months (May-June 2026) | mean cost | 18.63 | 18.69 | −0.06 [−0.22, 0.14] | 1.00 | Inconclusive |
| Later months (May-June 2026) | CVaR | 55.28 | 56.46 | −1.18 [−2.11, −0.25] | 0.20 | No clear difference |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.79 | 14.83 | −0.04 [−0.13, 0.06] | 1.00 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 40.13 | 40.25 | −0.12 [−0.57, 0.46] | 1.00 | Inconclusive |

**Hybrid against PPO given the same number of simulated orders:** better on 0 of 6, not worse on 3, worse on 0.

| Setting | Measure | Hybrid (PPO, then evolution) (hs) | PPO, matched compute (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.78 | 10.85 | −0.07 [−0.16, 0.02] | 1.00 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 32.26 | 32.56 | −0.30 [−0.73, 0.13] | 1.00 | Inconclusive |
| Later months (May-June 2026) | mean cost | 18.63 | 18.88 | −0.25 [−0.58, 0.08] | 1.00 | No clear difference |
| Later months (May-June 2026) | CVaR | 55.28 | 55.66 | −0.38 [−1.51, 0.70] | 1.00 | Inconclusive |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.79 | 14.92 | −0.13 [−0.33, 0.05] | 1.00 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 40.13 | 40.38 | −0.25 [−0.87, 0.47] | 1.00 | Inconclusive |

**Evolution strategies alone against PPO:** better on 0 of 6, not worse on 6, worse on 0.

| Setting | Measure | Evolution strategies (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.84 | 11.37 | −0.54 [−1.01, −0.17] | 0.12 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 32.53 | 34.28 | −1.74 [−3.46, −0.42] | 0.12 | No clear difference |
| Later months (May-June 2026) | mean cost | 18.69 | 19.84 | −1.15 [−2.00, −0.49] | 0.12 | No clear difference |
| Later months (May-June 2026) | CVaR | 56.46 | 59.26 | −2.80 [−5.03, −0.95] | 0.12 | No clear difference |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.83 | 15.57 | −0.74 [−1.29, −0.30] | 0.12 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 40.25 | 42.31 | −2.05 [−3.66, −0.78] | 0.12 | No clear difference |

## Risk-budget control

Share of 10 budget levels at which the 95% upper bound of tail risk stays within the budget (criterion 90%).

| Method | Seeds | Budget levels met (%) | Per seed (%) |
|---|---|---|---|
| Evolution strategies | 5 | 60 | 60, 60, 60, 60, 60 |
| Hybrid (PPO, then evolution) | 5 | 64 | 70, 70, 60, 60, 60 |
| PPO | 5 | 56 | 40, 60, 60, 60, 60 |
| PPO, matched compute | 5 | 60 | 60, 60, 60, 60, 60 |

![Realised tail risk against the budget](figures/fig2_risk_budget.png)

## Unseen simulators, shifts and perturbations

Average cost (hs).

| Condition | Hybrid (PPO, then evolution) | PPO | Evolution strategies | PPO, matched compute | Almgren-Chriss | TWAP |
|---|---|---|---|---|---|---|
| KNN resampling | 8.66 | 8.71 | 8.68 | 8.66 | 8.77 | 10.15 |
| agent-based | 10.51 | 10.49 | 10.50 | 10.51 | 10.39 | 10.24 |
| generative | 7.76 | 7.99 | 7.79 | 7.85 | 7.81 | 8.65 |
| high volatility | 9.38 | 9.72 | 9.43 | 9.46 | 9.16 | 11.80 |
| longer horizon | 12.06 | 13.93 | 12.10 | 12.20 | 12.83 | 22.55 |
| larger order | 34.36 | 34.46 | 34.16 | 33.95 | 32.69 | 34.66 |
| baseline | 10.35 | 10.94 | 10.38 | 10.37 | 10.29 | 14.50 |
| observation noise | 10.90 | 12.12 | 11.27 | 11.33 | 10.84 | 14.97 |
| latency | 10.17 | 10.70 | 10.16 | 10.26 | 10.01 | 14.77 |
| missing book levels | 10.50 | 11.84 | 10.49 | 10.71 | 10.29 | 14.50 |
| activity x 0.8 | 9.99 | 10.64 | 10.00 | 10.05 | 9.95 | 13.24 |
| activity x 1.2 | 11.01 | 11.44 | 11.03 | 11.07 | 11.11 | 16.97 |

## Per stock

Average cost (hs).

| Day | Stock | Hybrid (PPO, then evolution) | PPO | Evolution strategies | Almgren-Chriss | TWAP |
|---|---|---|---|---|---|---|
| Test day | AAPL | 16.16 | 17.17 | 16.24 | 15.94 | 23.20 |
| Test day | GOOG | 7.80 | 8.46 | 7.82 | 7.95 | 13.06 |
| Test day | INTC | 8.37 | 8.48 | 8.45 | 8.35 | 8.98 |
| Later months | AAPL | 22.26 | 22.91 | 22.25 | 22.19 | 28.54 |
| Later months | GOOG | 15.50 | 16.73 | 15.49 | 15.29 | 21.09 |
| Later months | INTC | 18.14 | 19.87 | 18.33 | 18.29 | 31.91 |

## Compute

| Method | Runs | Simulated orders per run | Training time per run (min) |
|---|---|---|---|
| Hybrid (PPO, then evolution) | 10 | 202,752 | 106 |
| PPO | 10 | 20,480 | 22 |
| Evolution strategies | 10 | 202,752 | 93 |
| PPO, matched compute | 5 | 204,800 | 202 |
| PPO, residual simulator | 5 | 20,480 | 14 |
| Adversarial BRACE | 5 | 20,480 | 51 |
| Cross-simulator ensemble | 5 | 20,480 | 74 |
| Logistic-normal actor-critic | 5 | 20,480 | 15 |
| TWAP | 1 | n/a | 0 |
| TWAP with limit orders | 1 | n/a | 0 |
| VWAP | 1 | n/a | 0 |
| Almgren-Chriss | 1 | n/a | 7 |
| Best single expert | 1 | n/a | 10 |

## Part 2: method search

Candidates: four deep reinforcement-learning methods, four evolution methods and five combinations (deep RL first, then an evolution-searched correction) in stage A; stage B (fixed at 19:55, before any part-2 result) adds the rest of the deep-RL x evolution grid and two further evolution methods (ARS, SNES); stage C (fixed at 21:10) adds every part-1 method and fixed schedule as a candidate and OpenAI-ES on the robust part-1 policies. Rules fixed before training (configs/n25_search.yaml): the method with the best validation-day score is selected; only then is it compared with PPO on the test day, the later months and the held-out stocks.

**Table 8. Ranking on the validation day (11 Dec 2025).**

| Rank | Method | Approach | Stage | Seeds | Validation cost (hs) | Validation tail risk (hs) | Score [95% CI] |
|---|---|---|---|---|---|---|---|
| 1 | Almgren-Chriss | schedule | C | 1 | 11.39 | 34.60 | 11.39 |
| 2 | Best single expert | schedule | C | 1 | 11.41 | 35.19 | 11.41 |
| 3 | Almgren-Chriss + cross-entropy method | schedule + evolution | D | 5 | 11.41 | 34.46 | 11.41 [11.39, 11.42] |
| 4 | Budget-aware Almgren-Chriss | schedule | D | 1 | 11.42 | 34.43 | 11.42 |
| 5 | Almgren-Chriss + OpenAI-ES | schedule + evolution | D | 5 | 11.43 | 34.32 | 11.43 [11.39, 11.48] |
| 6 | Almgren-Chriss + genetic algorithm | schedule + evolution | D | 5 | 11.43 | 34.36 | 11.43 [11.40, 11.47] |
| 7 | Almgren-Chriss + separable CMA-ES | schedule + evolution | D | 5 | 11.43 | 34.31 | 11.43 [11.40, 11.47] |
| 8 | A2C + genetic algorithm | combination | B | 5 | 11.46 | 35.13 | 11.46 [11.44, 11.47] |
| 9 | PPO + separable CMA-ES | combination | A | 5 | 11.46 | 35.31 | 11.46 [11.45, 11.47] |
| 10 | PPO (residual simulator) + OpenAI-ES | combination | C | 5 | 11.47 | 34.52 | 11.47 [11.44, 11.52] |
| 11 | Seed ensemble: PPO (residual simulator) + OpenAI-ES | seed ensemble | D | 1 | 11.47 | 34.93 | 11.47 |
| 12 | A2C + separable CMA-ES | combination | B | 5 | 11.48 | 34.98 | 11.48 [11.46, 11.49] |
| 13 | Seed ensemble: A2C + genetic algorithm | seed ensemble | D | 1 | 11.48 | 35.31 | 11.48 |
| 14 | SNES | evolution | B | 5 | 11.51 | 35.27 | 11.51 [11.46, 11.58] |
| 15 | A2C + cross-entropy method | combination | B | 5 | 11.52 | 35.28 | 11.52 [11.48, 11.58] |
| 16 | OpenAI-ES | evolution | A | 10 | 11.50 | 35.50 | 11.87 [11.53, 12.32] |
| 17 | Cross-simulator ensemble | deep RL | C | 5 | 11.54 | 35.33 | 11.88 [11.50, 12.58] |
| 18 | BRACE + OpenAI-ES | combination | C | 5 | 11.47 | 34.87 | 11.96 [11.43, 12.95] |
| 19 | Cross-entropy method | evolution | A | 5 | 11.52 | 35.70 | 12.02 [11.57, 12.56] |
| 20 | PPO + cross-entropy method | combination | A | 5 | 11.50 | 35.18 | 12.02 [11.48, 13.03] |
| 21 | Seed ensemble: PPO + separable CMA-ES | seed ensemble | D | 1 | 11.48 | 35.75 | 12.07 |
| 22 | PPO, matched compute | deep RL | C | 5 | 11.52 | 35.42 | 12.10 [11.50, 13.25] |
| 23 | Ensemble + OpenAI-ES | combination | C | 5 | 11.50 | 35.18 | 12.22 [11.46, 13.64] |
| 24 | PPO (matched compute) + OpenAI-ES | combination | C | 5 | 11.48 | 35.37 | 12.35 [11.43, 14.13] |
| 25 | PPO + OpenAI-ES | combination | A | 10 | 11.48 | 35.27 | 12.37 [11.54, 13.49] |
| 26 | A2C + OpenAI-ES | combination | A | 5 | 11.48 | 35.49 | 12.61 [11.68, 13.61] |
| 27 | Genetic algorithm | evolution | A | 5 | 11.52 | 35.34 | 12.64 [11.50, 14.90] |
| 28 | A2C + ARS | combination | B | 5 | 11.51 | 35.34 | 12.70 [11.46, 15.09] |
| 29 | A2C + SNES | combination | B | 5 | 11.50 | 35.58 | 12.93 [11.49, 14.71] |
| 30 | PPO + SNES | combination | B | 5 | 11.50 | 35.32 | 12.94 [11.49, 14.56] |
| 31 | PPO + ARS | combination | B | 5 | 11.47 | 35.48 | 13.42 [11.43, 15.57] |
| 32 | PPO + genetic algorithm | combination | A | 5 | 11.53 | 35.24 | 13.52 [11.48, 16.71] |
| 33 | Separable CMA-ES | evolution | A | 5 | 11.50 | 35.80 | 14.66 [11.47, 18.44] |
| 34 | PPO, residual simulator | deep RL | C | 5 | 11.51 | 35.68 | 14.78 [11.47, 20.66] |
| 35 | ARS | evolution | B | 5 | 11.51 | 35.94 | 15.10 [12.73, 17.48] |
| 36 | Adaptive Almgren-Chriss (A11) | adaptive schedule | D | 5 | 11.55 | 36.26 | 18.40 [12.54, 28.16] |
| 37 | PPO | deep RL | A | 10 | 11.59 | 36.27 | 19.81 [13.30, 28.62] |
| 38 | A2C | deep RL | A | 5 | 11.67 | 36.66 | 25.93 [12.49, 48.64] |
| 39 | Double DQN + separable CMA-ES | combination | B | 5 | 11.59 | 37.31 | 27.78 [19.47, 42.58] |
| 40 | Adversarial BRACE | deep RL | C | 5 | 11.68 | 36.93 | 33.38 [11.43, 77.23] |
| 41 | Double DQN + ARS | combination | B | 5 | 11.70 | 38.49 | 39.71 [30.19, 51.59] |
| 42 | Double DQN + OpenAI-ES | combination | B | 5 | 11.67 | 38.67 | 41.56 [27.82, 60.13] |
| 43 | Double DQN + SNES | combination | B | 5 | 11.76 | 39.23 | 47.55 [26.70, 65.98] |
| 44 | Double DQN + cross-entropy method | combination | B | 5 | 11.67 | 40.72 | 62.00 [52.64, 74.86] |
| 45 | Double DQN + genetic algorithm | combination | B | 5 | 11.55 | 41.80 | 72.65 [61.52, 90.57] |
| 46 | Double DQN | deep RL | A | 5 | 11.47 | 42.51 | 79.72 [72.49, 87.12] |
| 47 | VWAP | schedule | C | 1 | 12.10 | 46.56 | 120.79 |
| 48 | TWAP | schedule | C | 1 | 12.10 | 46.56 | 120.79 |
| 49 | Logistic-normal actor-critic (residual simulator) | deep RL | C | 5 | 13.14 | 47.57 | 131.99 [104.31, 152.96] |
| 50 | TWAP with limit orders | schedule | C | 1 | 18.80 | 47.41 | 136.01 |
| 51 | Logistic-normal actor-critic | deep RL | A | 5 | 13.04 | 49.90 | 155.21 [134.00, 176.42] |

![Validation-day score of every candidate](figures/fig3_method_search.png)

**Stage A (the 13 candidates registered at 13:00): selected method PPO + separable CMA-ES.** Against PPO it is clearly better on 1 of 6 comparisons, not worse on 6, worse on 0; the registered claim is not supported as stated.

**Table 9. PPO + separable CMA-ES against PPO.**

| Setting | Measure | PPO + separable CMA-ES (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.75 | 11.37 | −0.62 [−1.11, −0.25] | 0.095 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 31.98 | 34.27 | −2.30 [−4.08, −0.88] | 0.095 | No clear difference |
| Later months (May-June 2026) | mean cost | 18.67 | 19.84 | −1.18 [−2.10, −0.45] | 0.095 | No clear difference |
| Later months (May-June 2026) | CVaR | 54.94 | 59.41 | −4.47 [−7.31, −2.14] | 0.049 | Better |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.81 | 15.57 | −0.76 [−1.33, −0.31] | 0.095 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 40.22 | 42.31 | −2.09 [−3.89, −0.49] | 0.095 | No clear difference |

**Stage B (28 candidates, fixed at 19:55): selected method A2C + genetic algorithm.** Against PPO it is clearly better on 1 of 6 comparisons, not worse on 6, worse on 0; the registered claim is not supported as stated.

**Table 9b. A2C + genetic algorithm against PPO.**

| Setting | Measure | A2C + genetic algorithm (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.78 | 11.37 | −0.60 [−1.12, −0.12] | 0.088 | No clear difference |
| Test day (12 Dec 2025) | CVaR | 31.80 | 34.27 | −2.47 [−4.32, −0.92] | 0.086 | No clear difference |
| Later months (May-June 2026) | mean cost | 18.72 | 19.84 | −1.13 [−2.10, −0.23] | 0.088 | No clear difference |
| Later months (May-June 2026) | CVaR | 55.05 | 59.41 | −4.36 [−7.08, −2.00] | 0.047 | Better |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.80 | 15.57 | −0.77 [−1.35, −0.24] | 0.086 | No clear difference |
| Held-out stocks (MSFT, AMZN) | CVaR | 39.94 | 42.31 | −2.37 [−4.10, −0.91] | 0.086 | No clear difference |

**Stage C (42 candidates, fixed at 21:10; the final answer of stages A-C): selected method Almgren-Chriss.** Against PPO it is clearly better on 6 of 6 comparisons, not worse on 6, worse on 0; the registered claim is supported.

**Table 9c. Almgren-Chriss against PPO.**

| Setting | Measure | Almgren-Chriss (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.72 | 11.37 | −0.65 [−1.13, −0.29] | 0.039 | Better |
| Test day (12 Dec 2025) | CVaR | 30.46 | 34.27 | −3.82 [−5.53, −2.52] | 0.005 | Better |
| Later months (May-June 2026) | mean cost | 18.61 | 19.84 | −1.23 [−2.11, −0.58] | 0.039 | Better |
| Later months (May-June 2026) | CVaR | 53.12 | 59.41 | −6.28 [−8.84, −4.30] | 0.004 | Better |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.76 | 15.57 | −0.81 [−1.36, −0.39] | 0.039 | Better |
| Held-out stocks (MSFT, AMZN) | CVaR | 38.59 | 42.31 | −3.72 [−5.33, −2.46] | 0.005 | Better |

**Table 10. Every candidate everywhere** (average cost and tail risk in hs, mean over seeds; descriptive, no test).

| Method | Test day (12 Dec 2025): cost | Test day (12 Dec 2025): tail risk | Later months (May-June 2026): cost | Later months (May-June 2026): tail risk | Held-out stocks (MSFT, AMZN): cost | Held-out stocks (MSFT, AMZN): tail risk | KNN resampling | agent-based | generative | high volatility | longer horizon | larger order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Almgren-Chriss | 10.72 | 30.46 | 18.61 | 53.12 | 14.76 | 38.59 | n/a | n/a | n/a | n/a | n/a | n/a |
| Best single expert | 11.22 | 31.15 | 19.39 | 55.72 | 14.98 | 39.31 | n/a | n/a | n/a | n/a | n/a | n/a |
| Almgren-Chriss + cross-entropy method | 10.66 | 30.18 | 18.50 | 53.65 | 14.59 | 38.50 | n/a | n/a | n/a | n/a | n/a | n/a |
| Budget-aware Almgren-Chriss | 10.48 | 29.87 | 18.17 | 53.06 | 14.49 | 38.22 | n/a | n/a | n/a | n/a | n/a | n/a |
| Almgren-Chriss + OpenAI-ES | 10.61 | 30.14 | 18.44 | 53.27 | 14.61 | 38.36 | n/a | n/a | n/a | n/a | n/a | n/a |
| Almgren-Chriss + genetic algorithm | 10.81 | 30.42 | 18.77 | 54.03 | 14.67 | 38.58 | n/a | n/a | n/a | n/a | n/a | n/a |
| Almgren-Chriss + separable CMA-ES | 10.58 | 30.10 | 18.41 | 53.30 | 14.58 | 38.35 | n/a | n/a | n/a | n/a | n/a | n/a |
| A2C + genetic algorithm | 10.78 | 31.80 | 18.72 | 55.05 | 14.80 | 39.94 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO + separable CMA-ES | 10.75 | 31.98 | 18.67 | 54.94 | 14.81 | 40.22 | 8.68 | 10.50 | 7.75 | 9.40 | 12.11 | 34.05 |
| PPO (residual simulator) + OpenAI-ES | 10.54 | 30.81 | 18.30 | 53.31 | 14.58 | 38.75 | n/a | n/a | n/a | n/a | n/a | n/a |
| Seed ensemble: PPO (residual simulator) + OpenAI-ES | 10.57 | 31.01 | 18.31 | 53.94 | 14.53 | 38.68 | n/a | n/a | n/a | n/a | n/a | n/a |
| A2C + separable CMA-ES | 10.69 | 31.82 | 18.50 | 54.57 | 14.73 | 39.63 | n/a | n/a | n/a | n/a | n/a | n/a |
| Seed ensemble: A2C + genetic algorithm | 10.70 | 31.71 | 18.47 | 54.87 | 14.70 | 39.80 | n/a | n/a | n/a | n/a | n/a | n/a |
| SNES | 10.82 | 32.60 | 18.73 | 55.68 | 14.91 | 40.43 | n/a | n/a | n/a | n/a | n/a | n/a |
| A2C + cross-entropy method | 10.77 | 32.24 | 18.80 | 55.51 | 14.80 | 39.85 | n/a | n/a | n/a | n/a | n/a | n/a |
| OpenAI-ES | 10.83 | 32.50 | 18.71 | 56.45 | 14.83 | 40.25 | 8.68 | 10.50 | 7.79 | 9.45 | 12.11 | 34.16 |
| Cross-simulator ensemble | 10.93 | 32.89 | 18.78 | 56.44 | 14.94 | 40.25 | n/a | n/a | n/a | n/a | n/a | n/a |
| BRACE + OpenAI-ES | 10.59 | 30.94 | 18.36 | 53.74 | 14.63 | 38.98 | n/a | n/a | n/a | n/a | n/a | n/a |
| Cross-entropy method | 10.77 | 32.66 | 18.61 | 55.58 | 14.79 | 40.31 | 8.74 | 10.50 | 7.73 | 9.50 | 12.01 | 34.15 |
| PPO + cross-entropy method | 10.86 | 32.77 | 18.95 | 56.28 | 14.90 | 40.29 | 8.66 | 10.48 | 7.81 | 9.33 | 12.24 | 34.97 |
| Seed ensemble: PPO + separable CMA-ES | 10.77 | 32.13 | 18.70 | 55.55 | 14.74 | 40.27 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO, matched compute | 10.84 | 32.52 | 18.83 | 55.57 | 14.92 | 40.34 | n/a | n/a | n/a | n/a | n/a | n/a |
| Ensemble + OpenAI-ES | 10.66 | 31.45 | 18.61 | 54.09 | 14.72 | 39.42 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO (matched compute) + OpenAI-ES | 10.76 | 32.18 | 18.60 | 55.62 | 14.73 | 39.74 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO + OpenAI-ES | 10.78 | 32.23 | 18.63 | 55.29 | 14.79 | 40.12 | 8.66 | 10.51 | 7.76 | 9.38 | 12.07 | 34.36 |
| A2C + OpenAI-ES | 10.74 | 31.93 | 18.54 | 54.93 | 14.71 | 39.92 | 8.65 | 10.53 | 7.74 | 9.39 | 12.01 | 33.96 |
| Genetic algorithm | 10.78 | 32.39 | 18.73 | 55.84 | 14.77 | 40.03 | 8.70 | 10.46 | 7.84 | 9.41 | 12.10 | 33.56 |
| A2C + ARS | 10.80 | 32.50 | 18.72 | 55.93 | 14.81 | 40.14 | n/a | n/a | n/a | n/a | n/a | n/a |
| A2C + SNES | 10.79 | 32.25 | 18.61 | 54.79 | 14.78 | 40.02 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO + SNES | 10.84 | 32.53 | 18.85 | 56.05 | 14.87 | 40.56 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO + ARS | 10.83 | 32.53 | 18.81 | 56.44 | 14.83 | 40.69 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO + genetic algorithm | 10.73 | 32.16 | 18.72 | 55.54 | 14.84 | 40.00 | 8.67 | 10.49 | 7.74 | 9.38 | 12.02 | 33.93 |
| Separable CMA-ES | 10.82 | 32.64 | 18.80 | 55.87 | 14.86 | 40.24 | 8.67 | 10.54 | 7.80 | 9.52 | 12.09 | 34.39 |
| PPO, residual simulator | 10.87 | 32.57 | 18.90 | 57.11 | 14.99 | 40.69 | n/a | n/a | n/a | n/a | n/a | n/a |
| ARS | 10.84 | 33.01 | 18.69 | 56.06 | 14.82 | 40.63 | n/a | n/a | n/a | n/a | n/a | n/a |
| Adaptive Almgren-Chriss (A11) | 12.54 | 35.44 | 20.87 | 62.65 | 15.60 | 42.26 | n/a | n/a | n/a | n/a | n/a | n/a |
| PPO | 11.37 | 34.27 | 19.84 | 59.41 | 15.57 | 42.31 | 8.72 | 10.48 | 7.99 | 9.74 | 13.93 | 34.46 |
| A2C | 11.49 | 34.42 | 19.92 | 58.77 | 15.84 | 42.88 | 8.82 | 10.54 | 8.00 | 9.95 | 14.01 | 34.09 |
| Double DQN + separable CMA-ES | 11.92 | 38.19 | 22.63 | 87.36 | 15.37 | 47.11 | n/a | n/a | n/a | n/a | n/a | n/a |
| Adversarial BRACE | 11.80 | 34.50 | 20.43 | 61.77 | 15.69 | 42.16 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN + ARS | 12.08 | 40.18 | 22.50 | 89.94 | 15.67 | 49.35 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN + OpenAI-ES | 12.26 | 40.99 | 23.91 | 99.11 | 15.83 | 51.80 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN + SNES | 12.39 | 41.81 | 23.33 | 95.86 | 16.08 | 50.94 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN + cross-entropy method | 13.28 | 46.04 | 23.66 | 101.01 | 16.45 | 54.99 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN + genetic algorithm | 14.19 | 49.66 | 24.49 | 114.14 | 16.18 | 59.50 | n/a | n/a | n/a | n/a | n/a | n/a |
| Double DQN | 15.25 | 52.41 | 26.57 | 123.60 | 16.91 | 64.51 | 9.24 | 9.04 | 8.55 | 10.35 | 24.71 | 29.17 |
| VWAP | 15.49 | 46.73 | 27.18 | 86.65 | 19.46 | 53.45 | n/a | n/a | n/a | n/a | n/a | n/a |
| TWAP | 15.49 | 46.73 | 27.18 | 86.65 | 19.46 | 53.45 | n/a | n/a | n/a | n/a | n/a | n/a |
| Logistic-normal actor-critic (residual simulator) | 19.25 | 56.59 | 37.32 | 120.41 | 23.24 | 67.55 | n/a | n/a | n/a | n/a | n/a | n/a |
| TWAP with limit orders | 22.83 | 53.48 | 42.34 | 129.43 | 23.67 | 67.15 | n/a | n/a | n/a | n/a | n/a | n/a |
| Logistic-normal actor-critic | 19.63 | 58.83 | 36.60 | 123.80 | 23.37 | 69.98 | 11.51 | 8.52 | 11.08 | 13.66 | 33.62 | 35.37 |

**Table 11. Risk-budget control of the candidates** (share of 10 budget levels met; criterion 90%).

| Method | Seeds | Budget levels met (%) |
|---|---|---|
| PPO | 3 | 53 |
| A2C | 3 | 50 |
| Double DQN | 3 | 0 |
| Logistic-normal actor-critic | 3 | 0 |
| OpenAI-ES | 3 | 60 |
| Separable CMA-ES | 3 | 60 |
| Cross-entropy method | 3 | 60 |
| Genetic algorithm | 3 | 60 |
| PPO + OpenAI-ES | 3 | 67 |
| PPO + separable CMA-ES | 3 | 63 |
| PPO + cross-entropy method | 3 | 60 |
| PPO + genetic algorithm | 3 | 63 |
| A2C + OpenAI-ES | 3 | 63 |

**Part 2: provenance and checks.**

- Amendment (2026-11-12 19:00, written before any part-2 selection (e12_val) or test evaluation of a new method existed; 25 of the 50 search runs were trained, 15 were training): The cluster's SLURM controller stopped starting jobs at about 16:10 (sbatch "I/O error writing script/environment to file"), so the GTX 1080 Ti nodes that part 1 used for evaluation could not be used. The rest of part 2 moved to the institute's DGX B200 (one B200 GPU, PyTorch 2.7.1 with CUDA 12.8, because PyTorch 2.1.2 does not run on B200). Training of the remaining runs is shared between the cluster's two Quadro GP100 nodes (6 runs) and the B200 (19 runs); training hardware does not enter the comparison. Every part-2 evaluation runs on the B200, including new evaluations of PPO, OpenAI-ES and PPO + OpenAI-ES on every set part 2 reads, so that every part-2 comparison uses one kind of GPU. Part-1 numbers stay as reported (GTX 1080 Ti). A file-by-file comparison of the two GPUs' episodes for the same policies is reported (report/dgx_repro.md); a smoke test already showed identical costs for six of seven policy types and a different one for the logistic-normal actor-critic. Rules, candidates, seeds, budgets, selection score, selection set, confirmation comparisons and decision rule are unchanged.
- Part-2 evaluation hardware: 0, NVIDIA B200, 570.195.03, 183359 MiB; torch 2.7.1+cu128 cuda 12.8 numpy 1.26.4.
- Same policies on both GPU types (part-1 GTX 1080 Ti against part-2 hardware): Compared files: 429; identical: 43. Largest difference in a policy's mean cost: 1.2789 hs; median 0.0038 hs.
- Independent check, part 1: Numbers recomputed independently from the episode files: 522; mismatches: 0.
- Independent check, part 2: Numbers recomputed independently from the episode files: 175; mismatches: 0.

## Part 2, stage D: corrections on Almgren-Chriss, adaptive schedule, seed ensembles, fresh stocks

Stage D was fixed on 13 Nov 2026 at 06:10 (configs/n25_search.yaml, stage_d), after every stage A-C result was known, so it is reported separately and the stage-C answer above is unchanged. It adds 9 candidates (the same evolution-searched correction on top of the calibrated Almgren-Chriss schedule with four search methods, the adaptive Almgren-Chriss schedule A11, seed ensembles of the three best learned stage-C candidates, and a budget-aware Almgren-Chriss) and a confirmation set that no policy had been evaluated on before: five stocks never used in the study (NVDA, TSLA, AMD, AVGO, NFLX, the five most active unused stocks on the test day), with a simulator built by the study's own procedure. Selection uses the same validation-day score over all candidates of stages A-D (Table 8, stage column). Only the fresh-stock comparisons are decisive.

**Stage D selected method: Almgren-Chriss; against PPO on the seen sets (reported, not decisive):** better on 6 of 6, not worse on 6, worse on 0.

**Table 12. Almgren-Chriss against PPO, seen sets (reported, not decisive).**

| Setting | Measure | Almgren-Chriss (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Test day (12 Dec 2025) | mean cost | 10.72 | 11.37 | −0.65 [−1.13, −0.29] | 0.039 | Better |
| Test day (12 Dec 2025) | CVaR | 30.46 | 34.27 | −3.82 [−5.53, −2.52] | 0.005 | Better |
| Later months (May-June 2026) | mean cost | 18.61 | 19.84 | −1.23 [−2.11, −0.58] | 0.039 | Better |
| Later months (May-June 2026) | CVaR | 53.12 | 59.41 | −6.28 [−8.84, −4.30] | 0.004 | Better |
| Held-out stocks (MSFT, AMZN) | mean cost | 14.76 | 15.57 | −0.81 [−1.36, −0.39] | 0.039 | Better |
| Held-out stocks (MSFT, AMZN) | CVaR | 38.59 | 42.31 | −3.72 [−5.33, −2.46] | 0.005 | Better |

**Stage D selected method: Almgren-Chriss; against PPO on the fresh stocks (decisive):** better on 2 of 2, not worse on 2, worse on 0; the stage-D claim is supported.

**Table 13. Almgren-Chriss against PPO, fresh stocks (decisive).**

| Setting | Measure | Almgren-Chriss (hs) | PPO (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Fresh stocks (NVDA, TSLA, AMD, AVGO, NFLX; 12 Dec 2025) | mean cost | 20.32 | 21.01 | −0.69 [−0.90, −0.49] | <0.001 | Better |
| Fresh stocks (NVDA, TSLA, AMD, AVGO, NFLX; 12 Dec 2025) | CVaR | 67.46 | 73.28 | −5.81 [−7.34, −4.50] | <0.001 | Better |

**Best learned candidate (Almgren-Chriss + cross-entropy method, lowest validation score among non-schedule candidates) against Almgren-Chriss on the fresh stocks:** better on 0 of 2, worse on 0.

**Table 14. Best learned candidate against Almgren-Chriss, fresh stocks.**

| Setting | Measure | Almgren-Chriss + cross-entropy method (hs) | Almgren-Chriss (hs) | Difference [95% CI] | p (Holm) | Outcome |
|---|---|---|---|---|---|---|
| Fresh stocks (NVDA, TSLA, AMD, AVGO, NFLX; 12 Dec 2025) | mean cost | 20.46 | 20.32 | 0.14 [0.02, 0.31] | 0.26 | Inconclusive |
| Fresh stocks (NVDA, TSLA, AMD, AVGO, NFLX; 12 Dec 2025) | CVaR | 67.69 | 67.46 | 0.23 [0.02, 0.44] | 0.26 | Inconclusive |

**Table 15. Every candidate on the fresh stocks** (in validation-rank order; descriptive).

| Method | Stage | Seeds | Fresh stocks: cost [95% CI] | Fresh stocks: tail risk [95% CI] |
|---|---|---|---|---|
| Almgren-Chriss | C | 1 | 20.32 | 67.46 |
| Best single expert | C | 1 | 19.94 | 68.59 |
| Almgren-Chriss + cross-entropy method | D | 5 | 20.46 [20.34, 20.62] | 67.69 [67.49, 67.90] |
| Budget-aware Almgren-Chriss | D | 1 | 20.63 | 67.61 |
| Almgren-Chriss + OpenAI-ES | D | 5 | 20.44 [20.32, 20.57] | 67.26 [66.57, 67.69] |
| Almgren-Chriss + genetic algorithm | D | 5 | 19.99 [19.63, 20.27] | 67.16 [66.43, 67.72] |
| Almgren-Chriss + separable CMA-ES | D | 5 | 20.42 [20.19, 20.62] | 67.06 [66.33, 67.63] |
| A2C + genetic algorithm | B | 5 | 20.67 [20.54, 20.79] | 70.32 [69.55, 70.88] |
| PPO + separable CMA-ES | A | 5 | 20.68 [20.58, 20.80] | 69.46 [68.12, 71.19] |
| PPO (residual simulator) + OpenAI-ES | C | 5 | 20.72 [20.68, 20.76] | 68.67 [68.00, 69.26] |
| Seed ensemble: PPO (residual simulator) + OpenAI-ES | D | 1 | 20.67 | 68.15 |
| A2C + separable CMA-ES | B | 5 | 20.59 [20.51, 20.70] | 68.89 [68.14, 69.63] |
| Seed ensemble: A2C + genetic algorithm | D | 1 | 20.75 | 70.49 |
| SNES | B | 5 | 20.83 [20.62, 21.06] | 70.99 [69.54, 72.44] |
| A2C + cross-entropy method | B | 5 | 20.69 [20.56, 20.87] | 69.47 [68.22, 70.73] |
| OpenAI-ES | A | 10 | 20.68 [20.61, 20.77] | 70.33 [69.47, 71.15] |
| Cross-simulator ensemble | C | 5 | 20.74 [20.49, 21.02] | 70.78 [69.90, 71.87] |
| BRACE + OpenAI-ES | C | 5 | 20.76 [20.62, 20.96] | 69.35 [67.76, 71.46] |
| Cross-entropy method | A | 5 | 20.79 [20.51, 21.10] | 70.52 [68.40, 72.62] |
| PPO + cross-entropy method | A | 5 | 20.67 [20.46, 20.84] | 70.24 [69.05, 71.61] |
| Seed ensemble: PPO + separable CMA-ES | D | 1 | 20.62 | 68.63 |
| PPO, matched compute | C | 5 | 20.66 [20.49, 20.93] | 70.05 [68.39, 71.94] |
| Ensemble + OpenAI-ES | C | 5 | 20.58 [20.38, 20.72] | 68.16 [66.74, 69.28] |
| PPO (matched compute) + OpenAI-ES | C | 5 | 20.71 [20.57, 20.86] | 69.90 [68.40, 71.43] |
| PPO + OpenAI-ES | A | 10 | 20.63 [20.50, 20.74] | 69.62 [68.39, 70.85] |
| A2C + OpenAI-ES | A | 5 | 20.67 [20.53, 20.82] | 69.32 [68.19, 70.89] |
| Genetic algorithm | A | 5 | 20.69 [20.40, 21.08] | 69.85 [68.08, 71.54] |
| A2C + ARS | B | 5 | 20.66 [20.26, 21.10] | 69.80 [67.10, 72.63] |
| A2C + SNES | B | 5 | 20.63 [20.45, 20.82] | 69.75 [67.91, 71.64] |
| PPO + SNES | B | 5 | 20.62 [20.40, 20.81] | 69.92 [68.61, 71.46] |
| PPO + ARS | B | 5 | 20.67 [20.45, 20.83] | 70.34 [68.66, 71.99] |
| PPO + genetic algorithm | A | 5 | 20.96 [20.66, 21.36] | 71.24 [68.87, 73.77] |
| Separable CMA-ES | A | 5 | 20.70 [20.59, 20.84] | 70.52 [68.94, 72.40] |
| PPO, residual simulator | C | 5 | 20.97 [20.86, 21.08] | 71.92 [71.15, 72.70] |
| ARS | B | 5 | 20.92 [20.75, 21.09] | 71.68 [70.36, 72.99] |
| Adaptive Almgren-Chriss (A11) | D | 5 | 17.11 [16.50, 17.58] | 69.91 [68.51, 71.83] |
| PPO | A | 10 | 21.01 [20.81, 21.22] | 73.28 [71.96, 74.80] |
| A2C | A | 5 | 20.95 [20.46, 21.56] | 74.52 [70.99, 79.99] |
| Double DQN + separable CMA-ES | B | 5 | 19.66 [18.32, 21.00] | 66.02 [61.45, 70.50] |
| Adversarial BRACE | C | 5 | 20.64 [20.46, 20.76] | 74.52 [67.85, 86.60] |
| Double DQN + ARS | B | 5 | 19.70 [18.18, 21.08] | 65.35 [59.12, 71.85] |
| Double DQN + OpenAI-ES | B | 5 | 18.96 [16.90, 20.79] | 64.80 [58.43, 70.11] |
| Double DQN + SNES | B | 5 | 19.71 [17.13, 21.99] | 67.72 [59.52, 78.23] |
| Double DQN + cross-entropy method | B | 5 | 17.94 [15.41, 20.94] | 66.78 [58.08, 78.91] |
| Double DQN + genetic algorithm | B | 5 | 14.87 [11.20, 17.84] | 58.70 [56.00, 61.40] |
| Double DQN | A | 5 | 12.24 [7.52, 16.64] | 61.09 [56.24, 66.79] |
| VWAP | C | 1 | 23.54 | 99.82 |
| TWAP | C | 1 | 23.54 | 99.82 |
| Logistic-normal actor-critic (residual simulator) | C | 5 | 17.35 [10.11, 23.30] | 97.99 [84.49, 108.07] |
| TWAP with limit orders | C | 1 | 3.82 | 53.37 |
| Logistic-normal actor-critic | A | 5 | 14.73 [8.69, 20.11] | 92.98 [81.30, 104.42] |

**Unregistered observation (added 14 Nov 2026, after the stage-D results were known; descriptive only).** On the fresh stocks the strategies that work with limit orders (TWAP with limit orders, the Double DQN order-placement policy) cost much less than every market-order schedule, including Almgren-Chriss, although they are among the worst on the validation day, test day and later months of the original stocks (Tables 8 and 15). Table 15b shows that the gap comes mainly from NVDA and TSLA (and AVGO, NFLX), not from AMD. These are the stocks whose price moves fastest relative to the price grid (real price variance per second in squared grid units, the simulator's calibration target: NVDA 6.43, TSLA 3.28, AMD 0.28, AVGO 0.55, NFLX 0.75, INTC 0.36, MSFT 0.32, AAPL 0.82, AMZN 0.72, GOOG 0.27; the first five are the fresh stocks); no original stock is in that range, so the study's selection day could not show this. The simulator's queues are thinner than the real ones on both stock sets (calibration report), so that alone does not explain the difference. This was not a registered comparison and is not a claim that these strategies are better; it says that the ranking of strategies may not carry over to very active, fast-moving stocks, which a registered test would have to check.

**Table 15b. Cost per stock in basis points of the arrival price** (lower is better; mean over seeds; descriptive).

| Method | Set | Seeds | NVDA | TSLA | AMD | AVGO | NFLX | INTC | AAPL | GOOG | Average of stocks (bps) | Limit orders per order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Almgren-Chriss | fresh stocks | 1 | 8.12 | 6.13 | 13.58 | 8.82 | 21.24 |  |  |  | 11.58 | 0.00 |
| TWAP | fresh stocks | 1 | 6.56 | 7.24 | 13.32 | 6.94 | 32.49 |  |  |  | 13.31 | 0.00 |
| TWAP with limit orders | fresh stocks | 1 | −7.11 | −0.15 | 15.71 | 4.26 | 16.45 |  |  |  | 5.83 | 10.00 |
| Double DQN (order placement) | fresh stocks | 5 | 0.62 | 2.49 | 13.41 | 6.61 | 20.03 |  |  |  | 8.63 | 2.33 |
| PPO | fresh stocks | 10 | 8.18 | 6.44 | 13.66 | 8.28 | 22.85 |  |  |  | 11.88 | 0.01 |
| Almgren-Chriss | original test day (training stocks) | 1 |  |  |  |  |  | 10.34 | 5.64 | 6.43 | 7.47 | 0.00 |
| TWAP | original test day (training stocks) | 1 |  |  |  |  |  | 11.98 | 8.59 | 10.22 | 10.26 | 0.00 |
| TWAP with limit orders | original test day (training stocks) | 1 |  |  |  |  |  | 25.98 | 9.12 | 17.54 | 17.54 | 10.00 |
| Double DQN (order placement) | original test day (training stocks) | 5 |  |  |  |  |  | 12.01 | 8.00 | 10.93 | 10.31 | 2.68 |
| PPO | original test day (training stocks) | 10 |  |  |  |  |  | 10.53 | 6.18 | 6.68 | 7.80 | 0.00 |

**Table 16. Unseen simulators, shifts and perturbations, all on the B200** (average cost, hs; the 10 best stage-C candidates, every stage-D candidate and PPO; descriptive).

| Method | KNN resampling | agent-based | generative | high volatility | longer horizon | larger order | baseline | observation noise | latency | missing book levels | activity x 0.8 | activity x 1.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Almgren-Chriss | 8.77 | 10.59 | 7.76 | 9.63 | 12.55 | 33.13 | 10.41 | 10.52 | 10.53 | 10.41 | 9.96 | 11.42 |
| Best single expert | 8.89 | 10.26 | 7.89 | 9.32 | 14.36 | 32.85 | 10.83 | 11.37 | 10.49 | 10.83 | 10.22 | 11.82 |
| Almgren-Chriss + cross-entropy method | 8.72 | 10.43 | 7.79 | 9.22 | 12.58 | 32.74 | 10.21 | 10.75 | 9.93 | 10.21 | 9.87 | 10.99 |
| Budget-aware Almgren-Chriss | 8.79 | 10.43 | 7.75 | 9.22 | 11.99 | 32.69 | 10.06 | 10.58 | 9.76 | 10.06 | 9.72 | 10.76 |
| Almgren-Chriss + OpenAI-ES | 8.72 | 10.46 | 7.76 | 9.29 | 12.37 | 32.79 | 10.20 | 10.65 | 9.99 | 10.21 | 9.86 | 10.99 |
| Almgren-Chriss + genetic algorithm | 8.67 | 10.42 | 7.82 | 9.30 | 13.01 | 32.84 | 10.35 | 10.83 | 10.19 | 10.38 | 9.98 | 11.24 |
| Almgren-Chriss + separable CMA-ES | 8.64 | 10.46 | 7.77 | 9.30 | 12.28 | 32.81 | 10.18 | 10.63 | 9.96 | 10.18 | 9.82 | 10.97 |
| A2C + genetic algorithm | 8.67 | 10.46 | 7.82 | 9.27 | 12.46 | 33.75 | 10.36 | 11.04 | 10.05 | 10.63 | 10.03 | 10.98 |
| PPO + separable CMA-ES | 8.68 | 10.51 | 7.75 | 9.40 | 12.11 | 34.03 | 10.35 | 10.99 | 10.17 | 10.53 | 10.02 | 10.96 |
| PPO (residual simulator) + OpenAI-ES | 8.70 | 10.48 | 7.73 | 9.33 | 11.90 | 33.48 | 10.13 | 10.70 | 9.91 | 10.20 | 9.83 | 10.83 |
| Seed ensemble: PPO (residual simulator) + OpenAI-ES | 8.52 | 10.43 | 7.73 | 9.26 | 11.99 | 33.32 | 10.10 | 10.76 | 9.82 | 10.15 | 9.78 | 10.78 |
| A2C + separable CMA-ES | 8.67 | 10.46 | 7.74 | 9.31 | 12.08 | 33.67 | 10.26 | 10.90 | 10.04 | 10.32 | 9.94 | 10.88 |
| Seed ensemble: A2C + genetic algorithm | 8.58 | 10.47 | 7.72 | 9.28 | 12.06 | 33.96 | 10.29 | 10.80 | 9.99 | 10.40 | 9.94 | 10.82 |
| SNES | 8.70 | 10.54 | 7.75 | 9.53 | 12.05 | 34.34 | 10.39 | 11.31 | 10.21 | 10.46 | 10.03 | 11.02 |
| A2C + cross-entropy method | 8.67 | 10.46 | 7.77 | 9.30 | 12.13 | 34.10 | 10.33 | 11.10 | 10.07 | 10.43 | 9.96 | 10.95 |
| OpenAI-ES | 8.68 | 10.53 | 7.78 | 9.47 | 12.06 | 34.23 | 10.38 | 11.26 | 10.19 | 10.50 | 10.00 | 11.06 |
| Cross-simulator ensemble | 8.68 | 10.47 | 7.83 | 9.39 | 12.51 | 33.77 | 10.42 | 11.49 | 10.17 | 10.80 | 10.15 | 11.06 |
| Seed ensemble: PPO + separable CMA-ES | 8.81 | 10.43 | 7.78 | 9.29 | 12.14 | 33.89 | 10.35 | 10.95 | 10.11 | 10.40 | 9.90 | 10.91 |
| Adaptive Almgren-Chriss (A11) | 9.43 | 10.31 | 8.42 | 9.77 | 17.37 | 33.15 | 12.17 | 12.51 | 11.70 | 12.17 | 11.13 | 13.34 |
| PPO | 8.76 | 10.50 | 7.99 | 9.78 | 13.91 | 34.55 | 10.98 | 12.13 | 10.81 | 11.87 | 10.64 | 11.50 |

**Table 17. Risk-budget control, all on the B200** (share of the 10 budget levels at which the 95% upper bound of tail risk is within the budget; criterion 90%).

| Method | Seeds | Budget levels met (%) | Per seed (%) |
|---|---|---|---|
| PPO | 3 | 53 | 40, 60, 60 |
| OpenAI-ES | 3 | 60 | 60, 60, 60 |
| PPO + separable CMA-ES | 3 | 63 | 60, 70, 60 |
| A2C + separable CMA-ES | 3 | 67 | 60, 70, 70 |
| A2C + cross-entropy method | 3 | 67 | 70, 60, 70 |
| A2C + genetic algorithm | 3 | 67 | 70, 70, 60 |
| SNES | 3 | 60 | 60, 60, 60 |
| Cross-simulator ensemble | 3 | 60 | 60, 60, 60 |
| Almgren-Chriss | 1 | 70 | 70 |
| Best single expert | 1 | 60 | 60 |
| PPO (residual simulator) + OpenAI-ES | 3 | 70 | 70, 70, 70 |
| Almgren-Chriss + OpenAI-ES | 3 | 70 | 70, 70, 70 |
| Almgren-Chriss + separable CMA-ES | 3 | 70 | 70, 70, 70 |
| Almgren-Chriss + cross-entropy method | 3 | 70 | 70, 70, 70 |
| Almgren-Chriss + genetic algorithm | 3 | 70 | 70, 70, 70 |
| Adaptive Almgren-Chriss (A11) | 3 | 57 | 50, 60, 60 |
| Seed ensemble: A2C + genetic algorithm | 1 | 70 | 70 |
| Seed ensemble: PPO + separable CMA-ES | 1 | 60 | 60 |
| Seed ensemble: PPO (residual simulator) + OpenAI-ES | 1 | 70 | 70 |
| Budget-aware Almgren-Chriss | 1 | 70 | 70 |

![Tail risk against the risk budget, stage D](figures/fig4_stage_d_risk_budget.png)

**Stage D: provenance.**

- Registered 2026-11-13 06:10, written before any stage-D candidate was built, trained or evaluated and before any policy was evaluated on the fresh stocks below. Unlike stages A-C, every stage A-C result (validation, test day, later months, held-out stocks) was known when this was written. ((1) The stage-C selection (Almgren-Chriss) and its confirmation stay the registered result of stages A-C and are reported unchanged. (2) Stage D is reported as a separate, later stage. (3) Because the test day, later months and held-out stocks have been seen, the decisive check of stage D uses a confirmation set on which no policy has ever been evaluated (fresh stocks, below). The stage-D choices below were made without using any test-set number except the stage-C validation ranking (selection set), which picks the seed ensembles.)
- Clarification 2026-11-13 06:28, before any stage-D result: on the fresh stocks (2 comparisons) the better / not-worse rule reads as for 6 (better on at least half, i.e. 1 of 2, and not worse on the other). 'Learned candidate' in (b) = any candidate whose approach is not a fixed schedule (TWAP, TWAP with limit orders, VWAP, Almgren-Chriss, best expert, budget-aware Almgren-Chriss).
- Fresh-stock simulator (BRACE_N25F, built from the fresh stocks' own test-day data): residual model validation log-likelihood per event 1.625; price-move fit loss per stock NVDA 0.55, TSLA 0.38, AMD 0.23, AVGO 0.37, NFLX 0.34 (original five stocks, same day: 1.080; fit loss 0.11-0.45).
- Stage-D evaluation hardware: 0, NVIDIA B200, 570.195.03, 183359 MiB; torch 2.7.1+cu128 cuda 12.8 numpy 1.26.4.
- Training of the stage-D runs: cluster Quadro GP100 and GTX 1080 Ti nodes (the DGX node was reserved for another partition's job); every stage-D evaluation on the B200.

## Notes recorded before evaluation

- 2026-11-12 01:40 (data step finished for INTC, AAPL, AMZN; no calibration, training or evaluation had run): INTC traded near 40 USD on the training days and near 107-125 USD on the out-of-time days, with about twice the daily volatility; AAPL and AMZN moved by less than 15 %. The asset constants (coarse tick, average event size, price scale) are estimated on the training days, as registered, so the out-of-time simulator is a poorer description of INTC. The out-of-time comparisons stay pooled over the three training stocks as registered and are also reported per stock.
- 2026-11-12 05:45 (calibration steps done; no policy trained or evaluated): The likelihood budget of the adversary (used only by brace@qrr) comes from 4 bootstrap refits instead of 8: each refit took about 38 minutes on this data. The Hawkes simulators are validated on the first 150,000 validation events (the cap already used for their training events), because a full day did not fit in GPU memory.
- 2026-11-12 06:30 (calibration finished; first PPO runs training, nothing evaluated): Calibration quality (price-move fit loss; lower is better): training, validation, test and high-volatility simulators 0.04-0.99; out-of-time simulators 0.15 for AAPL but 1.7-2.8 for INTC, MSFT, AMZN and GOOG, with the price-move parameter at the edge of its grid. The out-of-time simulators therefore do not reproduce the 2026 days for four of the five stocks (asset constants come from December 2025, and three days months apart are pooled). The out-of-time comparisons are kept as registered but will be presented as a stress test under a shifted, poorly calibrated market, not as a faithful replay of 2026; AAPL is the only well-calibrated out-of-time stock and is also reported separately. Costs are several times higher in half-spread units than in the 2012 study (TWAP about 11 hs), because 2025 Nasdaq queues are small relative to the order sizes; cost levels are not comparable between the two studies.
- 2026-11-12 06:55 (7 of 10 PPO base runs trained; no evolution run started, nothing evaluated): The 2025 simulators are 5-6 times slower than the 2012 ones (a 20-iteration PPO run takes about 27 minutes with three runs per GPU). To finish in time, the evolution budget of the hybrid and of evolution alone is halved to 200,000 simulated episodes, and the compute control becomes PPO with 200 iterations (about 205,000 episodes, matching that budget) in place of 400. All other settings are unchanged.

## Limitations

- Five training days and five stocks; one test day. Intervals are bootstraps over 5-10 seeds.
- All evaluations are in calibrated simulators, not in the live market.
- The later-months simulators are poorly calibrated for four of the five stocks (see the notes above).
- Missing evaluation files: 0.
- Common random numbers: within one evaluation process, the first policy evaluated on a newly built simulator draws different random numbers from the policies evaluated after it, which all share identical draws (checked 13 Nov 2026). The draws come from the same distribution, so nothing is biased, but pairing across policies holds only for the later policies; every registered test compares seeds (or a fixed value), not paired episodes, except the stage-D comparison of two single policies, whose paired bootstrap stays valid without pairing.
- Stage D was designed after the stage A-C results were known; only its fresh-stock comparisons are free of that.
