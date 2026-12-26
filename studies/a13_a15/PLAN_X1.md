# PLAN X1: buying, larger orders, longer horizons, VWAP benchmark and crypto (fast extension)

Written 2026-11-28, before any X1 evaluation exists. Hashed in `PLAN_X1.sha256` before the evaluation jobs are
submitted. Status: **exploratory extension with a fixed analysis** (internal, single-author, not co-signed, not public).
Nothing here is confirmatory. Predictions are stated so that they can fail.

## Scope

- Fast version, as agreed with the authors on 2026-11-28:
  - stored policies only (no retraining);
  - recorded-flow replay only (no simulator buy side);
  - 10 methods plus the twin control.
- New order-placement actions (keep-queue, capped market order) are a separate step (X2). They need retraining and are
  not part of X1.

## Buy side by mirroring (no change to the simulator)

`scripts/x1_mirror.py` maps every sell-side replay window to its price mirror:

- bids and asks swap (queues and the initial book);
- reference price p becomes -p (relative to the window's first price);
- every event's book side swaps: L_bid i with L_ask i, C_bid i with C_ask i, M_bid with M_ask; unmapped events stay.

A seller in the mirrored book faces exactly the buyer's problem in the recorded book, with the same arrival price and
fills and negated prices. Its implementation shortfall is therefore the buyer's shortfall. The policies see
side-relative features (imbalance, signed flow, price move), as a sell policy deployed for buying would.

Two checks (gate): if either fails, X1 stops.

1. Involution: mirror(mirror(w)) == w, byte for byte, for every built set.
2. Independent pricing: `scripts/x1_validate.py` re-prices the logged child orders of the market-order schedules
   ac:0.01 and ac:4 on the mirrored fresh windows as buy orders on the original windows.
   - Separate code walks the recorded ask queues at decision times 20 + kT/N.
   - The remainder is bought at 20 + T.
   - Beyond the 3 visible levels the price is pref + 3.5.
   - Pass: at least 99.9 % of episodes agree within 1e-4 hs.

## Scenario cells

All cells replay recorded flow under the registered rule (instant refill, no persistent impact, beyond-window price
pref -/+ 3.5).

| cell | side | order size (fraction of daily volume) | horizon | windows | B |
|---|---|---|---|---|---|
| rp_fresh | sell | log-uniform 0.05 %-0.3 % (study) | 3 / 6 min (study) | rp_fresh (A13 E5, seed 2913) | 4096 |
| rp_fresh_buy | buy | study | study | mirror of rp_fresh (same episodes) | 4096 |
| rp_fresh_large | sell | 1 % | study | rp_fresh | 4096 |
| rp_fresh_buy_large | buy | 1 % | study | rp_fresh_buy | 4096 |
| rp_fresh_long | sell | study | 15 min | new, seed 2930 | 2048 |
| rp_fresh_long_buy | buy | study | 15 min | mirror of rp_fresh_long | 2048 |
| rp_fresh_long_large | sell | 1 % | 15 min | rp_fresh_long | 2048 |
| rp_fresh_long_buy_large | buy | 1 % | 15 min | rp_fresh_long_buy | 2048 |
| rp_crypto | sell | study | study | new: 12 crypto books, test split, seed 2955 | 2048 |
| rp_crypto_buy | buy | study | study | mirror of rp_crypto | 2048 |

Notes on the cells:

- **1 % of daily volume in 3 to 6 minutes is about 65 % to 130 % of the expected volume.** The participation cap
  (0.5 per interval) then forces most of the order into the final clean-up order, so these two cells are an
  **extreme-participation stress**. The 15-minute large cells (about 26 % participation) are the realistic
  large-order case.
- **Sensitivity (deep book).** The same evaluation is repeated with the A13 E4 / A14 F1 deep book at h = 0 (`--half-life 0`)
  for the four large-order cells and the two crypto cells, where depth matters most.
- **Fresh data.** IEX DEEP+, 107 days (2026-06-15 to 11-13), 16 stocks, as in A13 E5 / A14 / A15.
- **Crypto.** 12 books:
  - Coinbase, Bitfinex, Binance and Deribit;
  - BTC, ETH and SOL;
  - 6 test sessions;
  - the study's processed events, never used for replay before.

  The policies were trained on Nasdaq stocks, so crypto is a transfer test.

## Methods (stored policies; 5 seeds per learned method)

1. TWAP (`twap@qrr`).
2. The Almgren-Chriss market-order frontier `ac:<kT>`, kT in {0.01, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}.
3. POV (`pov@qrr`).
4. KL-robust AC (`a9_kl@qrr`).
5. Cartea-Jaimungal (`cj@qrr`).
6. Plain BRACE policy (`stack@qr` s0-4).
7. BRACE with the adversary (`brace@qrr` s0-4).
8. BRACE + SNES (`ppo_snes@qr` s0-4).
9. Double DQN placement (`ddqn_place@qr` s0-4).
10. Posterior ensemble (`a3@qrr` s0-4).

Also evaluated:

- **Control:** the twin `stack@qrr` (s0-4).
- **Extra references:** VWAP schedule (`vwap@qrr`) and calibrated AC (`ac_cal@qrr`).
- **Speed-matched clones:** `cloneG` of `ppo_snes@qr` and of `stack@qr`, for the registered-rule cells only.

## Outcomes and statistics

- **Costs.**
  - Primary: implementation shortfall in half-spreads, `is_hs`.
  - Secondary: `is_bps`.
  - Cost against the interval VWAP, defined now: market VWAP of the recorded market orders inside [20, 20 + T] at the
    coarse best quote (sell market order at pre-event pref - 1/2, buy at pref + 1/2), relative to the arrival
    price. The cost is 2 VWAP_rel + is_hs (mirrored cells: the same on the mirrored windows, which is the buyer's
    VWAP cost). If the window has no recorded market order, VWAP is the arrival price.
- **Statistics.** Mean and CVaR95 per method.
  - Uncertainty: the A13/A14 two-way bootstrap (calendar days x seeds, R = 10000). Fresh cells use
    `fresh_days.json` days; crypto uses its 6 sessions (wide intervals expected).

## Questions (per cell; Holm across the cells of each question, alpha 0.05)

- **Q1 (C1 on new scenarios).** Plain BRACE CVaR95 minus TWAP CVaR95 < 0.
  - *Prediction:* holds in the buy cell and the study-size 15-minute cells; may fail at 1 % (forced orders) and
    reverses under the deep book (as F1).
- **Q2 (H_A on new scenarios).** BRACE + SNES CVaR95 minus its cloneG < 0 (registered rule).
  - *Prediction:* holds in the buy cell; uncertain elsewhere.
- **Q3 (AC frontier).** Frontier regret D (A13 `frontier_D`, 12 AC points) of each learned method.
  - *Prediction:* no learned method lies below the frontier in any cell (D < 0 after Holm).
- **Q4 (adversary).** brace minus twin, CVaR95 and mean.
  - *Prediction:* no consistent CVaR95 benefit (as A15); a mean-cost penalty.
- **Q5 (buy vs sell).** Paired buy-minus-sell cost per method on identical episodes.
  - *Prediction:* within noise for schedules.
  - Differences reflect the sample's price drift over the 107 days and side asymmetry of the books.
- **Q6 (VWAP).** Ranking of the 10 methods by mean VWAP cost.
  - *Prediction:* the ranking by VWAP cost differs from the ranking by shortfall mainly through speed (fast
    methods lose against VWAP when prices are drifting).

Reporting: every cell, every method, both rules where run, failures as prominently as successes. No cell or method is
dropped after the results are seen. Anything added after this plan is labelled post hoc.

## Reproducibility gate

The rp_fresh sell cell repeats evaluations that already exist (E5, F3, F15: same windows, draws and policies). These
must agree within 1e-4 hs, or X1 stops.
