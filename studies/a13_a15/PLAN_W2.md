# PLAN W2: a triggered BRACE variant for normal days and bad days (selection on development data, test on untouched days)

Written 2026-11-29, before any cost of any W2 variant exists, including the smoke test's. Hashed in `PLAN_W2.sha256`
before any W2 output is read. Status:

- the selection stage is exploratory, on development data;
- the U25 tests are confirmatory for the selected variant (internal, single-author, not co-signed);
- results on the 107 fresh days are exploratory, because the idea for the variant came from fresh-day analyses (H_A, W1).

## Motivation (stated before any variant result)

On the fresh days the BRACE policies pay a mean premium over TWAP on typical orders and save on the worst ones, when
the price moves against the order (W1). The premium comes from trading faster on every order. A variant that trades
like TWAP until the price moves against the order, and only then hands the order to a BRACE policy, should keep most
of the tail saving and avoid most of the premium. A static Almgren-Chriss schedule cannot condition on the price path,
so such a variant could in principle lie below the AC frontier.

## Variants (no retraining; `scripts/w2_eval.py`)

- `trig:<rid>:<theta>`: TWAP (the study's `run:twap@qrr_s0`) until the reference price is `theta` half-spreads or
  more below the arrival price; from then on (latched per order) the study policy `run:<rid>`. No trigger at the
  last decision.
- Learned candidates (eligible for selection):
  - `ppo_snes@qr`, seeds 0-4;
  - `stack@qr`, seeds 0-4;
  - each with theta in {2, 4, 6} hs.
  - That makes 6 candidates.
- Classical controls (not eligible): `trigac:<kT>:<theta>`, the same trigger followed by an AC schedule of urgency kT
  over the remaining horizon on the inventory held at the trigger, kT in {3, 6} and theta in {2, 4, 6}.

## Stage 1: selection on development data

- Data: the study's 11 development replay sets (`a13stats.SETS`), with 2,048 orders each, and the same windows and
  draws as the stored study runs. Sell side only.
- Metric: the 11-set averages of mean cost and CVaR95 (hs), each a seed mean.
- Rule, applied mechanically:
  1. A candidate is eligible if its 11-set average CVaR95 is below TWAP's.
  2. Among the eligible candidates, select the one with the lowest 11-set average mean cost (ties: the lower CVaR95).
  3. If no candidate is eligible, stop: there is no confirmatory test, and the development result is reported.
- All candidates and controls are reported.

## Stage 2: confirmatory tests on U25 (untouched IEX days of 2025)

- **Data.** `roots/u25/u25_days.json`: the 16 study stocks on IEX, 2025-01-01..2025-10-31.
  - Removed: the 10 month-end training days and the validation day of the study's IEX retraining, and early closes.
  - Kept: every second remaining day, in date order.
  - Windows: `rp_u25`, 4,096 sell orders, window seed 2971, registered replay rule.
  - No result of any kind has been computed on these days.
- **Methods evaluated:**
  - the selected variant V* (5 seeds);
  - TWAP;
  - the plain BRACE policy (`stack@qr`, 10 seeds) and BRACE + SNES (5 seeds);
  - the AC grid (12 urgencies), KL-robust AC and calibrated AC;
  - the classical control with V*'s theta (both kT).
- **Statistics.** Two-way bootstrap, days x seeds, R = 10,000, one-sided p-values, Holm across T1-T3.
- **Tests** (hs):
  - **T1 (normal-day premium removed):** mean(V*) - mean(plain BRACE) < 0.
  - **T2 (bad days):** CVaR95(V*) - CVaR95(TWAP) < 0.
  - **T3 (beyond classical urgency):** frontier regret D(V*) < 0 against the 12-point AC grid (definition as in the
    paper; not-reachable counts as D at the endpoint).
- **Secondary, no correction:**
  - mean(V*) - mean(TWAP);
  - CVaR95(V*) - CVaR95(plain BRACE);
  - V* minus the classical control with the same theta (mean and CVaR95), which shows how much of any gain is BRACE's
    and how much is the trigger's;
  - the share of orders triggered.
- **Reading rule.**
  - T1 and T2 supported: "V* keeps BRACE's tail protection against TWAP without BRACE's premium on normal orders".
  - T3 supported: "V* lies below the classical AC frontier".
  - Each test is stated separately; failures are reported.

## Stage 3: the 107 fresh days (exploratory)

The same contrasts on `rp_fresh` (4,096 orders), labelled exploratory.
