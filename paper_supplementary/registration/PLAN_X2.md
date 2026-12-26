# PLAN X2: new order-placement actions (keep-queue, capped market order)

Written 2026-11-28, after the X2 code check (`out/X2_check.json`, equivalence part) and before any X2 evaluation on
recorded flow. Hashed in `PLAN_X2.sha256`. Status: **exploratory, fixed analysis** (internal, single-author).

## What is added, and what cannot be added

The study's book has 3 coarse levels per side, and level 1 is about one spread wide. An order "inside the spread" or
"at the mid" therefore has no place in this book, and X2 does not add one.

X2 adds two actions, in subclasses only (`scripts/x2_env.py`); the study's code is unchanged:

- **CAP**, for each child size u: a marketable limit order at the best quote, immediate-or-cancel.
  - It fills against the best visible bid queue only, up to that queue's volume.
  - The rest stays in inventory and is not walked into the book.
- **KEEP**: keep the resting limit order with its queue position.
  - The study's environment cancels and re-posts every interval, so a resting order always loses its priority.

Further details:

- **Action table:** 27 actions; the study's 21 keep their indices.
- **Observation:** + 3 features of the resting order (volume / Q, level / K, share of its queue ahead), for policies
  trained here only.

**Code check, job 168769.** Random sequences of the study's 21 actions and 6 study schedules give identical costs in
the study's environment and the X2 environment: max |difference| = 0. The step-level CAP / KEEP checks are re-run
with the corrected test (job 168805).

## Part 1: rule-based placement variants (no training)

Schedules (TWAP; AC at kappaT = 2), each with five placement rules:

| rule | meaning |
|---|---|
| MO | every child as a market order (study: `twap@qrr`, `ac:2`) |
| L1 re-post | child at the best ask, cancelled and re-posted every interval (study: `twap_l1@qrr`; AC: `ac_lo@qrr`, which also crosses when behind) |
| CAP | every child as a capped market order (`x:twap:cap`, `x:ac2:cap`) |
| L1 KEEP | child at the best ask; KEEP while it rests unless behind its own schedule by more than 10 % of Q, then re-post (`x:twap:l1_keep`, `x:ac2:l1_keep`) |
| L1 KEEP + CAP | as L1 KEEP, but cross with a CAP order when behind (`x:twap:l1_keep_cap`, `x:ac2:l1_keep_cap`) |

Cells: the X1 windows and draws, at kappa = 18.58.

| cell | side | fill rule / book |
|---|---|---|
| rp_fresh, rp_fresh_buy | sell, buy | registered (resting order dropped when the price moves through it) |
| rp_fresh_tt, rp_fresh_buy_tt | sell, buy | A12 trade-through rule (it first fills at its price up to the recorded volume) |
| rp_fresh, rp_fresh_buy at h = 0 | sell, buy | deep book (A14 F1 / X1 sensitivity) |
| rp_fresh_long, rp_fresh_long_buy | sell, buy, 15 min | registered |

## Part 2: learned placement (retraining)

Plain BRACE (`stack`, PPO on the QR simulator, the study's config and budgets) is trained in two arms, 5 seeds each.
Both use the X2 observation and a behaviour prior refitted in that arm.

- **arm27:** 27 actions; prior experts are the study's 10 plus `twap_cap`, `twap_l1_keep` and `ac2_cap`.
- **arm21:** the study's 21 actions and the study's 10 experts.

Both arms are evaluated on the Part 1 cells, next to TWAP and the AC frontier from X1.

## Outcomes and statistics

As X1: is_hs (primary), is_bps; mean and CVaR95; two-way bootstrap (days x seeds, R = 10000); frontier regret D
against the X1 AC frontier of the same cell; Holm across cells per question.

## Questions and predictions

- **Q1.** Does KEEP (queue priority) lower the mean cost of a passive schedule relative to L1 re-post?
  - *Prediction:* yes, under both fill rules, on both sides.
- **Q2.** Does CAP lower cost relative to MO?
  - *Prediction:*
    - mean: little difference under the registered rule (overflow is cheap there);
    - CVaR95: lower under the deep book;
    - in exchange: more volume left to the forced final order.
- **Q3.** Is any rule-based placement variant below the AC market-order frontier (D < 0)?
  - *Prediction:* passive variants can be, under the trade-through rule; that would echo the stress-simulator result
    (S7), where limit-order schedules were far better.
- **Q4 (Part 2).** arm27 minus arm21, mean and CVaR95 per cell; the share of decisions using CAP or KEEP.
  - *Prediction:* arm27 uses the new actions in at least 10 % of decisions and lowers mean cost on the trade-through
    cells; no effect on the registered cells.

Reporting: every cell, rule, side and arm, failures as prominently as successes; anything added later is post hoc.
