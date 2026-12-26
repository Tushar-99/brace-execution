# Deviations from the experimental design (PDF), with reasons

Each row is a decision made during implementation. **D** = data-driven (the specified data were not
available), **C** = compute-driven (the hardware allows a fraction of the PDF budget), **A** = an
implementation assumption the PDF leaves open. Everything here is also flagged `SCALED` or
commented in `configs/base.yaml`.

| # | PDF specification | Implemented | Type | Consequence |
|---|---|---|---|---|
| 1 | 16 Nasdaq stocks, 2019–2024, LOBSTER academic licence | 5 stocks (AAPL, AMZN, GOOG, INTC, MSFT), one day (2012-06-21), LOBSTER free sample files from a public mirror | D | No year-level splits, no 2020 stress period, no between-day variation. All results are intraday and single-day. |
| 2 | Splits: train 2019–21, val 2022H1, test 2022H2–2024 | Intraday temporal splits 09:45–13:15 / 13:15–14:15 / 14:15–15:45 (first and last 15 min dropped) | D | Test is the same day as training (temporal holdout only). |
| 3 | Hold out 4 of 16 assets (2 per tick regime) | MSFT (large tick) and AMZN (small tick) held out; INTC, AAPL, GOOG train | D | One held-out asset per regime. |
| 4 | Crypto: Coinbase L2/L3 via Tardis | Coinbase SOL-USD incremental L2 + trades, 2024-03-01, 14:30–21:00 UTC; executions told apart from cancels by trade matching (0.18% ambiguous) | D | L2 only; session volume rescaled to a 6.5 h "day"; evaluation-only simulator (QR family). |
| 5 | QR core for large-tick stocks; size-aware or QR-Hawkes core for small tick | Same QR core for all assets; small-tick assets coarse-grained to w = median spread (13–28 ticks) with p_ref hysteresis | A | Small-tick level 3 is often beyond the 10 visible LOBSTER levels (padded with zeros, as 5B prescribes). |
| 6 | Event sizes (QR with order sizes) | Fractional sizes in AES units drawn from 20 global bins (cap 100 AES) | A | Removes the rounding bias of unit sizes; keeps the large market orders that deplete queues. |
| 7 | θ, θ_reinit fitted to mid-price volatility | (θ, θ_reinit, c_stab) fitted by coordinate search to 60 s realised variance of p_ref **and** the time-weighted mean best-queue size | A | Plain Poisson QR (Model I) is non-stationary for INTC/MSFT: best queues grow without bound (mean 119–206 AES units vs 24 in data). A stationarity correction multiplies cancellation intensity by 1 + c_stab·(n − n_med)/n_med above the median best-queue size (c_stab = 8 for INTC/MSFT, 0–0.25 for small tick). It lowers the QR core's data likelihood (reported in E1 against an unstabilised reference). |
| 8 | ε from a day-level bootstrap | 30-minute block bootstrap of the training period, 8 refits × 5 epochs | D/C | ε reflects intraday estimation noise only. |
| 9 | g as a recurrent / state-space model with O(1) cost per event | GRU cell (hidden 32) over anonymous events plus a head on the current book; bound b = 1 (b = 8 as the "unbounded" ablation) | — | As specified. |
| 10 | Adversary g_φ updated by a score-function gradient | g_φ = ĝ + ψ(x, h)Φ, linear in a feature map that includes the fitted GRU state; sufficient statistics accumulated online inside the CUDA-graph simulator; Adam ascent on J_adv with penalty weights μ (the PDF's penalty form) | A | A tractable, low-variance parameterisation; the bound b holds by construction. |
| 11 | JAX / Flax / Optax | PyTorch 2.1 + manually captured CUDA graphs | C | The GTX 1080 Ti (sm_61) supports neither Triton nor recent JAX CUDA builds. CUDA graphs give an ≈7× speed-up over eager mode. |
| 12 | ABIDES (calibrated) as a held-out family | In-house agent-based market: zero-intelligence flow plus a strategic market maker (inventory skew, liquidity pulling, unwinding), momentum and fundamental traders | C | ABIDES is CPU-bound and infeasible at the required episode counts on 12 slow cores. The agents are stylised and only the zero-intelligence part is calibrated. |
| 13 | TRADES / MarS / LOB-S5 as the generative held-out family | Unconstrained GRU neural point process (no QR core, no bound, conditional sizes), trained by MLE | C | Captures the "unconstrained generative" property; far smaller than a foundation model. |
| 14 | MDQR (Bodor & Carlier 2025) | MDQR-lite: Markov neural intensities on the full book plus the last event type, with conditional sizes | C | Cross-queue dependence and sizes, without the original architecture. |
| 15 | KNN resampling (Giegrich et al.) | Nearest k-means cell (512 cells) and a uniformly sampled member's next transition | C | Approximate K-NN with K = cell size. |
| 16 | A3: NPE or MCMC posterior over a parametric simulator | Conjugate Gamma–Poisson posterior on QR intensities plus a θ perturbation on QR-Hawkes, redrawn every iteration; EPOpt across 4 posterior draws (worst 50%) | C | An exact posterior for the QR rates; Hawkes parameters are held at their MLE. |
| 17 | A5 MOPO: world-model ensemble disagreement | Disagreement (std of log-intensities) of a 4-member block-bootstrap MDQR-lite ensemble at each decision | C | Penalty is per decision, not per event. |
| 18 | Training horizons T ∈ {15, 30, 60} min; extrapolation to longer T | T ∈ {3, 6} min (one horizon per batch); extrapolation test 12 min | C | Same 10 decision epochs; shorter wall-clock horizons. |
| 19 | ~10⁷ decisions per run, 10 seeds (5 ablations), 10⁴ evaluation episodes | 20 PPO iterations × 1024 episodes × 10 decisions ≈ 2×10⁵ decisions; 3 seeds (2 for ablations and sensitivity); 2048 evaluation episodes per policy × environment (common random numbers) | C | Wider confidence intervals and lower power; under-trained policies are possible. |
| 20 | E9 held-out regime: top-decile volatility days | Top-quartile realised-volatility 5-minute windows of the test period, calibrated as a separate QR-R simulator | D | Intraday stress, not a day-level regime. |
| 21 | E12: OAT sweeps + Sobol over all hyperparameters | OAT over 13 settings of the full method (seed 0); Sobol (Saltelli/Jansen, N = 8) over 4 evaluation-time parameters | C | The AWR temperature, the number of epochs N and the residual architecture are not swept. |
| 22 | AB-A1 (g as GRU / S5 / Transformer), AB-A2 (Transformer policy encoder) | Not executed. AB-A2 is executed only as "action set without deeper limit levels" | C | Listed as not executed in AUDIT.md. |
| 23 | Policy ablations (AB-P*) relative to the full model | Relative to the full policy stack trained in nominal QR-R (no adversary) | C | Isolates each policy component without the adversary's cost. |
| 24 | Fees in the cost | fee_bps = 0 (configurable) | A | Costs are gross of exchange fees. |
| 25 | Exact limit-order handling | One resting child limit order at a time, cancelled and re-posted at each decision; cancellations ahead of the agent drawn uniformly over the queue (E12 varies this) | A | As in the PDF's assumption 5. |
| 26 | κ in basis points | κ and rewards in half-spread units (hs = IS / (tick_bps/2)); results reported in bps and hs | A | Dimensionless across assets (PDF 1.1, point 5). |
| 27 | 10⁴ evaluation episodes | 2048 for E4/E8; 1024 for E5, E6, E9, E12, E13 (GPUs shared with another user's job during the run) | C | Wider CIs on secondary sets. |
