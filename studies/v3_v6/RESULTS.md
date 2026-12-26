# BRACE v3: results of the limitation-mitigation programme

Updated 7 Dec 2026. All 17 specified v3 tests have outcomes. Section 11 includes the final W1c results and the follow-up numerical audit.

Plans, all hashed before their runs: PLAN_V3.md (ce4ad111), PLAN_V3_amend1.md (40f05975), PLAN_V3_amend2.md
(88548135), PLAN_V3_amend3.md (f97d115d), PLAN_V3_phase2.md (4a25a747), PLAN_V3_amend4.md (df042083),
PLAN_V3_amend5.md (c32a9be5). The active worktree is `v3` of BRACE_v2/full_implementation. The verified code snapshot is
`brace-v3-verified-20261207` at `e90b274`. Earlier snapshots are in provenance/. A test is supported when its Holm-adjusted one-sided p < 0.05. Costs are in half-spreads (hs).
CVaR95 is the mean of the worst 5 % of orders, computed per run and averaged over runs. Levels are shown side by
side, with no differences to TWAP as headlines.

## 0. What the results say

1. **BRACE's tail advantage over TWAP depends on how the book is modelled and on the benchmark.** On the real
   10-level IEX book it reverses (T1, T2): the slow schedules (TWAP, AC kT = 1) have the lowest tails, and the most
   urgent policies the highest. Against interval benchmarks (VWAP, time-weighted reference) TWAP also has the lowest
   tail (T4). With slow refill of consumed depth, costs rise steeply for every policy and timing stops mattering
   (h = inf: CVaR95 about 189 for all).
2. **The adversary helps where v2 saw the largest effect, and not elsewhere.** On untouched 2025 days at 15 minutes,
   with 10 v 10 seeds, adversarial BRACE has a lower CVaR95 than its no-adversary twin on both sides (T9, T10),
   at a higher mean. At the v2 horizons (T5, T6) the effect was not significant, and the tail does not fall steadily
   with the adversary budget (T11). Against its own adversary family at test time it is far more robust than its
   twin (T13), but less robust than BRACE + SNES, W6 BRACE and plain BRACE.
3. **No new variant beat the strong schedules.** A CVaR-optimal prior (W6; T7) and a VWAP objective (W3b; T12) gave no
   supported gain; MMM kT = 3 is better than W6 BRACE on both mean and CVaR95 in the registered replay.
4. **SNES's tail gain is not only extra training.** BRACE trained with PPO on as many simulated orders as BRACE +
   SNES (215 iterations, 10 seeds) reaches CVaR95 18.25 on the fresh days, against 19.35 after the usual 20
   iterations; BRACE + SNES is still lower at 16.93 (T14 supported). On the real deep book the longer-trained BRACE is
   no better (46.31, against 44.25 for BRACE and 33.74 for TWAP).
5. **Long horizons.** BRACE stays below TWAP at 30 and 60 minutes, but far above MMM, AC kT = 6 and BRACE + SNES.
6. **Training on the recorded book helped BRACE.** Fresh-day CVaR95 was 40.88 hs for retrained BRACE, 44.25 for original BRACE and 33.74 for TWAP. T16 was supported. TWAP was the validation-selected schedule, so T15 and T17 share the same unsupported comparison.
7. **Research scope.** Long-horizon retraining, endogenous market response and prospective execution remain future research questions.

## 1. Test outcomes at a glance

| Test | Question | Outcome |
|---|---|---|
| T1 | real 10-level book, h = 0: BRACE CVaR95 below TWAP | **not supported**: reversed (44.25 vs 33.74, Holm p 1.0) |
| T2 | real 10-level book, h = 0: BRACE + SNES CVaR95 below TWAP | **not supported**: reversed (50.19 vs 33.74, Holm p 1.0) |
| T3 | real 10-level book, h = 60 s: BRACE CVaR95 below TWAP | **not supported** (97.76 vs 94.92, Holm p 1.0) |
| T4 | interval-VWAP benchmark: BRACE CVaR95 below TWAP | **not supported**: reversed (15.97 vs 11.77, Holm p 1.0) |
| T5 | U25 sell: adversarial BRACE CVaR95 below its no-adversary twin | **not supported** (Holm p 0.220) |
| T6 | U25 buy: the same | **not supported** (Holm p 0.097) |
| T7 | W6 BRACE below the AC frontier at its own CVaR95 | **not supported** (Holm p 0.187) |
| T8 | W6 BRACE CVaR95 below TWAP on the real deep book | **not supported**: reversed (49.74 vs 33.74, Holm p 1.0) |
| T9 | U25 15 min sell: adversarial BRACE (10 seeds) below twin (10 seeds) | **supported** (42.53 vs 47.68, Holm p 0.0002) |
| T10 | U25 15 min buy: the same | **supported** (48.51 vs 54.90, Holm p < 0.0001) |
| T11 | CVaR95 falls as the adversary budget grows | **not supported** (rho -0.19, p 0.187) |
| T12 | VWAP-trained BRACE CVaR95 below TWAP on the VWAP benchmark | **not supported** (19.25 vs 11.77, p 1.0) |
| T13 | worst-case CVaR95 under a test-time adversary: adversarial BRACE below twin | **supported** at m = 1, 2, 4 (Holm p <= 0.0005); but see the levels |
| T14 | fresh days: BRACE + SNES CVaR95 below BRACE trained on the same number of orders | **supported** (16.93 vs 18.25, p < 0.0001) |
| T15 | real 10-level book, h = 0: BRACE trained on the real book (W1c) CVaR95 below TWAP | unsupported, W1c 40.88 vs TWAP 33.74 (section 11) |
| T16 | the same: W1c BRACE below BRACE (v2) | supported, 40.88 vs 44.25 |
| T17 | the same: W1c BRACE below the validation-best AC schedule | same comparison as T15, since validation selected TWAP |

## 2. Gates

- **G1 (deep book rebuilt from the raw 10-level books): passed, all 16 tickers.** On every event row, deep bins 1-3
  equal the registered queues exactly (max |difference| 0 shares), e.g. INTC 303,400,033 rows and NVDA 305 M rows.
  INTC was rebuilt with a bounded-memory builder after the original ran out of memory; that builder first
  reproduced QCOM's stored deep book exactly (7,775,143 rows).
- **Deep windows of the registered fresh episodes: passed.** For all 4,096 episodes, the event times and the
  registered queues read back from the deep tables equal the registered windows exactly (max |difference| 0). A
  bounded-memory builder was used; it gave output identical to the original on 6 tickers (1,536 episodes,
  2,988,738 rows) before the full run.
- **G2 (real deep book at h = 0 equals the registered replay where no order goes deep): failed at its pre-set
  tolerance.** On orders whose market orders never leave the visible levels, the maximum |difference| from the
  registered replay is 3.05e-4 hs for TWAP (one order of 1,352 above the 1e-4 limit; 210 above 1e-5) and 0.77e-4 to
  0.89e-4 hs for the 10 BRACE seeds. The mean signed difference is +4.5e-6 hs. A post hoc diagnostic (not part of
  the plan; out/G2.json) locates the source. The review's A14 extrapolated deep book (out_k18/F1, h = 0), which runs
  the same impact-replay simulator, shows exactly the same differences from the registered replay on the same
  orders. The v3 real deep book equals the A14 book on those orders: 0 for TWAP and all BRACE seeds, at most
  2.6e-5 hs over 24 policies. The gap therefore lies between the review's two simulators (registered replay vs
  impact replay) and predates v3; the real deep book adds nothing to it. At 1e-4 hs it is about 1e-5 of the
  CVaR95 levels below. We report the W1 results with this failure stated, not hidden.
- **G3 (benchmarks)**: the arrival cost is the stored cost by construction (identity). The interval VWAP is defined on
  99.6 % of fresh-day orders and on 93.3-100 % of the 11 study sets; CHI-X (93.3 %) is below the 95 % rule, so its
  VWAP figures cover only the orders where it is defined.

## 3. L3, benchmarks beyond the arrival price (W3a, W3b; T4, T12)

W3a re-scored every stored order against the interval VWAP of recorded market trades, the interval time-weighted
reference price, and the end-of-horizon reference price. Fresh IEX days (rp_fresh, 4,096 orders, CVaR95):

| Policy | arrival | VWAP | time-weighted ref. | end of horizon |
|---|---|---|---|---|
| TWAP | 22.61 | 11.77 | 8.66 | 23.81 |
| AC kT = 3 | 17.45 | 15.73 | 13.63 | 28.41 |
| AC kT = 6 | 17.31 | 19.05 | 17.45 | 31.60 |
| BRACE (10 seeds) | 19.35 | 15.97 | 14.64 | 26.75 |
| BRACE + SNES (5 seeds) | 16.93 | 19.53 | 18.27 | 31.64 |
| adversarial BRACE (5 seeds) | 22.98 | 17.91 | 17.15 | 23.41 |

Pooled over the 11 replay sets of the v2 study (CVaR95):

| Policy | arrival | VWAP | time-weighted ref. | end of horizon |
|---|---|---|---|---|
| TWAP | 24.31 | 10.73 | 6.59 | 26.78 |
| BRACE | 19.97 | 16.23 | 13.37 | 30.44 |
| BRACE + SNES | 16.57 | 21.74 | 19.06 | 36.74 |
| adversarial BRACE | 22.81 | 16.44 | 14.68 | 26.12 |

The tail gain holds against the arrival price only. Against the VWAP and the time-weighted reference, TWAP has the
lowest CVaR95 of these policies. TWAP spreads its sales evenly over the interval, so it tracks any interval average
closely. A policy that sells earlier or later than the interval average takes on tracking risk against that
benchmark, in both directions. Against the end-of-horizon price, BRACE's CVaR95 is also above TWAP's (26.75 vs 23.81
fresh; 30.44 vs 26.78 pooled); adversarial BRACE is slightly below TWAP there (23.41 vs 23.81 fresh; 26.12 vs
26.78 pooled).

**T12 (W3b): not supported.** BRACE trained on the VWAP-relative cost (10 seeds) has VWAP CVaR95 19.25 (mean 3.73),
against TWAP's 11.77 (mean 2.95). Day-clustered 95 % interval of the difference [5.97, 9.16], one-sided p 1.0, 4,080
orders with a defined VWAP. Its arrival CVaR95 is 16.78 (mean 3.74). In training, the mean VWAP-relative cost went
negative within 19 iterations (seed 0: -0.08, seed 3: -0.59). In the reactive simulator, a policy's own sales move the
interval VWAP, so it can lower its measured VWAP cost by depressing the benchmark. On recorded flow that lever
does not exist. This is our interpretation of the training curves, not a tested claim.

## 4. L4, recorded flow does not react (W4b; T3)

W4b measured how fast the 10-level book refills after large recorded market sells (22 days per stock), against
matched control times. The depth deficit does not halve within 300 s for 12 of the 16 stocks. Measured half-lives:
CMCSA 0.5 s, NFLX 1.7 s, PYPL 12.9 s, CSCO 29.8 s. So h = inf (consumed depth never refills during the episode) is
the realistic case for most of the universe, not a pessimistic bound.

T3 and the levels at h = 0, 10 s, 60 s and inf: section 7.

## 5. L5, long horizons (W5)

Fresh IEX days, registered replay, 1,024 orders, 107 days, day-clustered 95 % intervals in brackets.

30 minutes:

| Policy | mean | CVaR95 |
|---|---|---|
| TWAP | 3.00 [2.06, 3.96] | 37.26 [31.08, 44.70] |
| AC kT = 1 | 3.02 [2.14, 3.90] | 34.61 [28.90, 41.49] |
| AC kT = 3 | 3.35 [2.72, 3.98] | 25.54 [21.63, 30.15] |
| AC kT = 6 | 3.78 [3.25, 4.29] | 22.95 [19.57, 27.09] |
| MMM kT = 3 | 3.71 [3.19, 4.23] | 22.64 [19.11, 27.01] |
| BRACE (10 seeds) | 3.49 [2.72, 4.26] | 32.66 [27.92, 37.94] |
| BRACE + SNES (5 seeds) | 4.00 [3.49, 4.50] | 23.05 [19.75, 27.07] |
| adversarial BRACE (5 seeds) | 4.18 [3.43, 4.94] | 35.96 [30.57, 41.93] |

60 minutes:

| Policy | mean | CVaR95 |
|---|---|---|
| TWAP | 3.47 [2.23, 4.70] | 54.02 [45.92, 62.52] |
| AC kT = 1 | 3.48 [2.33, 4.62] | 50.26 [42.87, 58.18] |
| AC kT = 3 | 3.70 [2.88, 4.49] | 37.71 [32.28, 43.74] |
| AC kT = 6 | 4.05 [3.31, 4.78] | 34.97 [28.98, 41.44] |
| MMM kT = 3 | 3.81 [3.12, 4.48] | 33.70 [28.49, 39.77] |
| BRACE (10 seeds) | 3.57 [2.34, 4.75] | 51.59 [43.79, 59.81] |
| BRACE + SNES (5 seeds) | 4.26 [3.48, 5.03] | 36.17 [30.36, 42.62] |
| adversarial BRACE (5 seeds) | 3.89 [2.68, 5.08] | 52.13 [44.63, 59.63] |

Decision rule of amendment 4 (retrain for long horizons only if BRACE's CVaR95 at 30 or 60 minutes is above TWAP's):
**not triggered**. BRACE is below TWAP at both horizons (32.66 vs 37.26; 51.59 vs 54.02). Stated plainly, though, BRACE
loses most of its tail advantage as the horizon grows. At 60 minutes its CVaR95 is within TWAP's interval and about
15-18 hs above AC kT = 6, MMM kT = 3 and BRACE + SNES. The rule was fixed before these numbers and is kept as
written. The gap to the CVaR-optimal schedules is the stronger reason to retrain with long-horizon draws in a later
round.

## 6. L2, the adversary (W2a, W2b, W2c; T5, T6, T9, T10, T11, T13)

**T5 / T6 (U25, the v2 horizons, 5 v 5 seeds, 4,096 orders, 97 untouched 2025 days): not supported.** Adversarial
BRACE's CVaR95 was 38.02 against its twin's 39.30 selling (interval [-4.40, 2.38], Holm p 0.220). Buying, it was
39.53 against 43.30 ([-9.23, 0.55], raw p 0.048, Holm p 0.097). Means: 3.91 vs 3.07 selling, 3.69 vs 2.83 buying.

**T9 / T10 (U25 at 15 minutes, where v2 saw the largest effect; 10 v 10 seeds; new windows, 2,048 orders, 97 days):
supported, both sides.**

| U25, 15 minutes | Sell mean | Sell CVaR95 | Buy mean | Buy CVaR95 |
|---|---|---|---|---|
| TWAP | 2.52 [1.59, 3.45] | 47.88 [40.74, 55.36] | 3.65 [2.71, 4.57] | 51.97 [43.47, 61.37] |
| adversarial BRACE (10 seeds) | 3.17 [2.41, 3.91] | 42.53 [36.75, 48.62] | 4.50 [3.75, 5.26] | 48.51 [40.71, 57.13] |
| no-adversary twin (10 seeds) | 2.39 [1.45, 3.33] | 47.68 [40.55, 55.30] | 3.96 [2.98, 4.94] | 54.90 [45.03, 65.52] |

Differences in CVaR95 (adversarial minus twin): sell -5.15 [-8.17, -2.28], Holm p 0.0002; buy -6.39 [-9.53, -3.43],
p < 0.0001 (no resample of 10,000 at or above 0). The adversary buys a lower tail with a higher mean (+0.78 hs
selling, +0.54 hs buying). At 15 minutes the twin is no better than TWAP in the tail, and adversarial BRACE is below
both. At the shorter v2 horizons (T5/T6) the same comparison with 5 seeds was not significant. The evidence for the
adversary is therefore horizon-specific: clear at 15 minutes, not shown at 3-15 minutes pooled.

**T11 (dose-response, fresh days, 5 seeds per budget): not supported.** Spearman rho between the adversary budget
(eps 0, 0.5, 1, 2, 4) and per-seed CVaR95 was -0.19, one-sided permutation p 0.187.

| eps | 0 (twin) | 0.5 | 1 (BRACE) | 2 | 4 |
|---|---|---|---|---|---|
| CVaR95 | 23.32 | 22.88 | 22.98 | 22.63 | 21.64 |
| mean | 2.96 | 4.01 | 3.99 | 4.01 | 3.90 |

The direction is the expected one, but seed-to-seed spread with the adversary (per-seed CVaR95 18.6-30.1) is far
larger than the trend.

**W2a / T13 (test-time adversary in the QR-R training simulator, DGX).** BRACE's own adversary (v2 revised variant)
was optimised against each frozen policy for 20 Adam steps at budget multiplier m. Each policy was then evaluated on
2,048 episodes, clean and attacked, with common random numbers. **T13 is supported at every budget:** adversarial
BRACE's worst-case CVaR95 is below its twin's.

| m | adversarial BRACE (10 seeds) | twin (10 seeds) | exact permutation p (184,756 splits) | Holm p |
|---|---|---|---|---|
| 1 | 277.6 | 1,330.4 | 0.00001 | 0.00003 |
| 2 | 298.4 | 1,255.5 | 0.00003 | 0.00005 |
| 4 | 300.9 | 999.1 | 0.00053 | 0.00053 |

All policies, clean and attacked (CVaR95, mean of per-seed values; per-policy rows in out/W2a_table.csv):

| Policy | clean CVaR95 | attacked m = 1 | m = 2 | m = 4 |
|---|---|---|---|---|
| TWAP | 19.9 | 655.7 | 702.0 | 583.6 |
| AC kT = 1 | 19.3 | 460.3 | 573.4 | 507.0 |
| AC kT = 3 | 17.6 | 194.7 | 332.5 | 328.9 |
| AC kT = 6 | 17.4 | 57.5 | 49.8 | 172.9 |
| MMM kT = 3 | 17.6 | 1,124.6 | 1,039.3 | 1,059.1 |
| BRACE (10 seeds) | 17.9 | 220.5 | 294.7 | 235.3 |
| BRACE + SNES (5 seeds) | 17.6 | 59.7 | 65.7 | 64.8 |
| W6 BRACE (10 seeds) | 17.3 | 75.9 | 110.1 | 103.5 |
| adversarial BRACE (10 seeds) | 19.6 | 277.6 | 298.4 | 300.9 |
| no-adversary twin (10 seeds) | 19.8 | 1,330.4 | 1,255.5 | 999.1 |

Reading, with three cautions:
1. The attack is the adversary family adversarial BRACE was trained against, in the simulator it was trained in. T13
   shows robustness to that family, which is the claim adversarial training makes. It is not robustness to
   arbitrary market stress.
2. Adversarial BRACE is not the most robust policy here. BRACE + SNES (60-66), W6 BRACE (76-110) and AC kT = 6
   (50-173) stay well below adversarial BRACE's attacked CVaR95 (278-301). Plain BRACE (221-295), trained without the
   adversary on the QR simulator, is also below it at every m. Under this attack, finishing early limits the exposure the
   adversary can exploit; slow schedules (TWAP, AC kT = 1, the twin, MMM kT = 3) are hit hardest.
3. "Worst case" is the worst the 20-step search found, not a certified bound. The damage is not monotone in m (for
   example, AC kT = 6 at m = 2 vs m = 4, or the twin falling at m = 4), so the search is not exhaustive.

## 7. L1, the visible-level book (W1; T1, T2, G1, G2) and L4, persistent impact (T3)

The 10-level book was rebuilt from the raw IEX 10-level books for every registered event (G1 passed exactly). Every
frozen policy was re-evaluated on the same 4,096 fresh-day episodes, with consumed depth refilling with half-life
h. Day-clustered 95 % intervals in brackets; 107 days.

**T1, T2: not supported. The tail ordering reverses.** At h = 0:

| Policy | mean | CVaR95 |
|---|---|---|
| TWAP | 5.65 [5.28, 6.03] | 33.74 [31.32, 36.16] |
| AC kT = 1 | 5.82 [5.45, 6.19] | 33.46 [31.10, 35.78] |
| AC kT = 3 | 7.57 [7.16, 7.99] | 38.63 [35.76, 41.47] |
| AC kT = 6 | 9.53 [9.03, 10.06] | 47.89 [44.00, 51.78] |
| MMM kT = 3 | 9.79 [9.28, 10.33] | 49.72 [45.61, 53.80] |
| BRACE (10 seeds) | 8.51 [8.04, 8.99] | 44.25 [40.36, 48.25] |
| BRACE + SNES (5 seeds) | 10.17 [9.63, 10.73] | 50.19 [45.92, 54.42] |
| adversarial BRACE (5 seeds) | 12.34 [11.73, 12.97] | 62.23 [57.98, 66.45] |
| no-adversary twin (5 seeds) | 6.23 [5.79, 6.68] | 39.56 [35.84, 43.37] |
| W6 BRACE (10 seeds) | 9.37 [8.84, 9.91] | 49.74 [45.41, 54.04] |

BRACE minus TWAP in CVaR95: T1 +10.50 [7.95, 13.32]; T2 (BRACE + SNES) +16.44 [13.28, 19.74]; one-sided p 1.0 for both.
The registered replay prices market orders on the 3 visible levels and extrapolates beyond them. Under it, the
front-loaded policies had the lowest tails (BRACE 19.35, BRACE + SNES 16.93, TWAP 22.61). On the real book, large
early market orders sweep deep levels, and the ordering follows urgency: the slowest schedules (TWAP, AC kT = 1) have
the lowest mean and tail, and the most urgent (adversarial BRACE, BRACE + SNES, MMM, AC kT = 6) the highest. The
review's A14 extrapolated deep book had predicted this (BRACE 44.13 vs TWAP 31.52 in CVaR95); the real book
confirms it.

Caveat: even the real 10-level book is often exceeded. At h = 0, 40 % (TWAP) to 53 % (BRACE + SNES) of orders send a
market order beyond the 10 real coarse levels, where the A14 rule (window-mean visible level size) still fills in.

**T3 (h = 60 s): not supported.** BRACE 97.76 vs TWAP 94.92 (difference +2.84 [-0.07, 5.66], p 0.97). Levels by
half-life (CVaR95; mean in brackets):

| Policy | h = 0 | h = 10 s | h = 60 s | h = inf |
|---|---|---|---|---|
| TWAP | 33.74 (5.65) | 39.85 (7.10) | 94.92 (17.99) | 189.30 (34.63) |
| AC kT = 1 | 33.46 (5.82) | 39.48 (7.21) | 94.20 (17.94) | 189.11 (34.63) |
| AC kT = 3 | 38.63 (7.57) | 46.68 (9.30) | 106.77 (20.30) | 188.94 (34.66) |
| AC kT = 6 | 47.89 (9.53) | 58.69 (11.91) | 126.69 (24.09) | 189.07 (34.67) |
| MMM kT = 3 | 49.72 (9.79) | 60.13 (12.19) | 128.27 (24.43) | 188.64 (34.42) |
| BRACE (10 seeds) | 44.25 (8.51) | 50.36 (10.09) | 97.76 (19.74) | 188.82 (34.59) |
| BRACE + SNES (5 seeds) | 50.19 (10.17) | 59.32 (12.43) | 116.87 (23.86) | 188.97 (34.63) |
| adversarial BRACE (5 seeds) | 62.23 (12.34) | 66.03 (13.38) | 101.09 (19.68) | 187.94 (33.73) |

With slower refill, every policy's cost rises steeply. At h = inf (no refill within the episode, the realistic case
for 12 of 16 stocks per W4b), about 79 % of orders go past the real levels and all policies converge to a CVaR95
of about 188-189 hs. At that point, order size relative to displayed depth, not timing, sets the cost. This says the
study's order sizes are large relative to the displayed book. The h = inf numbers depend heavily on the A14 rule
beyond 10 levels and should be read as an order of magnitude.

Decision rule of amendment 4: T1 is not supported, so **W1c (a K = 10 queue-reactive calibration of the training
simulator, and retraining on it) becomes the first item of the next round**, with its own plan.

## 8. L6, a CVaR-optimal prior (W6; T7, T8)

BRACE retrained on a prior refit with the v2 experts plus AC kT 3, AC kT 6 and MMM kT 3 (10 seeds).

**T7 (fresh days, registered replay): not supported.** W6 BRACE has mean 3.57 [3.38, 3.75] and CVaR95 17.05
[15.35, 18.98]. Its CVaR95 is below every AC grid point (the lowest is AC kT = 6 at 17.31, mean 3.64) in the point
estimate and in 8,859 of 10,000 day resamples. In the other 1,141 resamples, W6's mean was at or above the
risk-matched AC mean in 934, so the pre-set rule (beyond-frontier resamples count as below) gives one-sided p 0.093,
Holm p 0.187. The interval over resamples where matching is defined is [-0.06, 0.36], not entirely below 0. MMM
kT = 3 (mean 3.50, CVaR95 15.83) is below W6 on both mean and tail.

**T8 (real deep book, h = 0): not supported, reversed.** W6 BRACE 49.74 vs TWAP 33.74 (difference +16.00
[12.90, 19.30]).

Fresh-day registered-replay levels (mean / CVaR95): TWAP 2.96 / 22.61; AC kT = 3 3.29 / 17.45; AC kT = 6 3.64 / 17.31;
MMM kT = 3 3.50 / 15.83; BRACE 3.47 / 19.35; BRACE + SNES 3.77 / 16.93; W6 BRACE 3.57 / 17.05; VWAP-trained BRACE
3.74 / 16.78; adversarial BRACE 3.99 / 22.98 (out/levels_fresh_reg.csv, with intervals). MMM kT = 3 on the fresh days comes from review_A13
out/W2F (a schedule: the kappa fix of out_k18 does not change it).

## 9. L9, equal training budget (T14)

BRACE + SNES starts from BRACE (20 PPO iterations, 20,480 simulated orders) and adds 200,000 SNES orders, so in v2
the two were compared at a ~10x difference in training orders. The `eqb` arm trains BRACE with PPO for 215
iterations (220,160 orders), everything else as v2, 10 seeds. It ran on the CPU cluster (amendment 5; the DGX queue
was about 43 h): 3.4-4.2 h per seed, 7 h on two slower nodes. All 10 trainings and evaluations finished without error
(seed 7 was rerun once after its first node lacked the Python path, before any training step).

**T14 (fresh days, registered replay, 4,096 orders, 107 days): supported.** BRACE + SNES CVaR95 16.93 against
equal-budget BRACE 18.25; difference -1.31 [-1.79, -0.87], one-sided p < 0.0001 (no resample of 10,000 at or above 0),
a family of its own. Levels side by side (day-clustered 95 % intervals):

| Policy | runs | mean | CVaR95 | per-run CVaR95 |
|---|---|---|---|---|
| TWAP | 1 | 2.96 [2.70, 3.23] | 22.61 [20.44, 25.01] | |
| BRACE (20 iterations) | 10 | 3.47 [3.26, 3.69] | 19.35 [17.48, 21.45] | 17.10-21.67 |
| equal-budget BRACE (215 iterations) | 10 | 3.66 [3.45, 3.86] | 18.25 [16.43, 20.29] | 18.11-18.40 |
| BRACE + SNES | 5 | 3.77 [3.59, 3.95] | 16.93 [15.27, 18.81] | 16.49-17.21 |

What the longer training does:
- It lowers BRACE's tail by about 1.1 hs, at a 0.19 hs higher mean, and nearly removes the seed-to-seed spread
  (per-run CVaR95 range 0.29 hs, against 4.57 hs after 20 iterations).
- The ten seeds converge to almost the same policy: the per-order costs of two seeds correlate at 0.996 on average
  (0.943 after 20 iterations). They also move further from the expert prior (mean KL 0.98 against 0.30) and use fewer
  market orders (5.3 against 7.4 per order). The checkpoints are distinct files with distinct outputs.
- BRACE + SNES is still 1.3 hs lower in the tail. So the pre-set reading applies: SNES's tail gain is not explained by
  its extra simulator orders alone. This compares training orders, not wall-clock time or tuning effort.

Training curves (training simulator, CVaR95 and mean over each iteration's 1,024 training orders, averaged over the
10 seeds; out/L9_training_curves.csv). These are training-batch numbers from a stochastic policy, not comparable to
the replay levels:

| iteration | 0 | 19 | 50 | 100 | 150 | 200 | 214 (last) |
|---|---|---|---|---|---|---|---|
| CVaR95 | 34.65 | 26.19 | 25.90 | 24.66 | 24.56 | 24.00 | 24.63 |
| mean | 6.08 | 5.06 | 5.11 | 5.12 | 5.12 | 5.07 | 5.13 |

Most of the gain comes in the first 20 iterations; after about 100 the curve is flat within its noise. The entropy
bonus is annealed over the whole run, as in v2, so iteration 19 of this run is not the same policy state as the end of
a 20-iteration run.

Real 10-level book at h = 0 (W1, descriptive): equal-budget BRACE has mean 9.38 [8.88, 9.89] and CVaR95 46.31
[42.33, 50.24], against BRACE 8.51 / 44.25, BRACE + SNES 10.17 / 50.19 and TWAP 5.65 / 33.74
(out/levels_W1_h0.csv). More training on the 3-level simulator does not help on the real book.

## 10. L7, few independent days, and L8, provenance

**L7.** Every test resamples whole trading days (day-clustered paired bootstrap, 10,000 resamples), and every level
in this file has a day-clustered 95 % interval. The data were the 107 fresh IEX days (rp_fresh) and the 97 untouched
2025 days (U25), none of which was used for training or selection. No test pooled the four fresh draws (rp_fresh to
rp_fresh4), and the crypto days named in PLAN_V3 for W2b were not used (the phase-2 plan moved W2b to U25 at 15
minutes). The independent-day count per test is therefore still 97-107. That is enough to separate the large effects
above (the deep-book reversal, the adversary at 15 minutes), not small ones.

**L8.** Plans were hashed before their runs; the stored hashes still match: PLAN_V3 ce4ad111, amend1 40f05975,
amend2 88548135, amend3 f97d115d, phase2 4a25a747, amend4 df042083, amend5 c32a9be5. Every output row carries the code
commit (bf933e8 plus the uncommitted v3 changes). The v3 code is not committed (by instruction); snapshots of the
diff and the new files are in provenance/ (latest v3_20261203_0257). Changes made after the plans, all for memory or
hardware and none changing a number:
- bounded-memory window and deep-book builders, each checked byte for byte against the original before use;
- per-policy job splitting;
- CPU defaults for the L9 trainings (amend 5);
- the equal-budget rows were added to out/levels_fresh_reg.csv and out/levels_W1_h0.csv; every other row is
  unchanged (checked).

## 11. W1c training and fresh-day results (T15–T17)

Plans: PLAN_V3_W1c.md (dd758928), amendment 1 (48bb5947: the training days processed as two halves, for memory),
amendment 2 (a356e8f1: seeds 3-9 trained alongside the dev runs, for time). All were hashed before any W1c policy
was evaluated anywhere. Code snapshot: provenance/v3_20261203_1707.

Design. BRACE is trained by PPO in the environment of the T1 test itself (the replay of recorded IEX flow on the real
10-level book, h = 0), on days no test uses, and selected on validation days only:
- training days: 99 IEX days, 2025-12-15 to 2026-05-14 (no early close among them; 2025-12-24 has no books on disk),
  as two consecutive halves of 50 and 49 days; validation days: 17 IEX days, 2026-05-19 to 2026-06-11;
- training pool: 32,768 windows (4 chunks of 8 sets of 1,024; one horizon per set, 3 or 6 minutes); validation set:
  2,048 windows drawn like the registered sets;
- arms: `ft` (starts from v2 BRACE of the same seed) and `pr` (starts from the prior); everything else as v2 BRACE,
  including the kappa range, so the CVaR budget is the one of T1 (k_ref 18.58);
- 200 PPO iterations, snapshots every 25; the (arm, iteration) with the lowest validation CVaR95 over seeds 0-2 is
  then trained to 10 seeds and tested once on the fresh days: T15 against TWAP, T16 against BRACE, T17 against the
  validation-best AC schedule (seed 20261207, Holm).

Data gates (all passed):
- events: the study's event builder holds every day of a stock in memory (up to 218 GB). A bounded-memory version
  (one day at a time) gave output identical to the original on 4 stocks of the validation days (QCOM 718,749 rows,
  META 933,205, AMD 3,005,904, TSLA 10,717,177: same table, same pandas frame, same meta) and was used for all 48
  stock-markets; peak memory below 9 GB;
- deep books, gate G1: on every one of the 1.28 billion training rows and the validation rows of all 16 stocks,
  deep bins 1-3 equal the registered queues exactly (max |difference| 0 shares);
- windows: the 4 training chunks and the validation set read back the registered queues and event times exactly
  (max |difference| 0).

### Training and selection

All 20 runs completed 200 PPO updates. Both initialization arms used ten seeds. An interruption on 4 December stopped the first set of jobs. Eighteen logs recorded shared-storage permission errors. All runs resumed from optimizer checkpoints on 6 December with their original seeds and update schedules. The validation table contains all 48 development snapshots and seven schedules on the same 2,048 episodes. Fine-tuning from v2 at iteration 150 gave the lowest validation CVaR95 (59.39 hs). The schedule selection chose TWAP (43.77 hs). The selection file was frozen before evaluation on fresh days.

### Held-out performance

Each of the ten selected seeds ran on the same 4,096 episodes from 107 fresh days. Lower costs are better. Brackets give 95% intervals from 10,000 whole-day resamples. The first row is the specified test setting. The remaining rows measure sensitivity to refill and book depth.

| Replay condition | Mean cost, hs [95% interval] | CVaR95, hs [95% interval] |
|---|---:|---:|
| 10 levels, immediate refill | 6.66 [6.23, 7.11] | 40.88 [37.50, 44.17] |
| 10 levels, 10 s half-life | 7.91 [7.41, 8.42] | 46.67 [42.81, 50.51] |
| 10 levels, 60 s half-life | 17.15 [16.21, 18.13] | 92.44 [84.85, 100.36] |
| 10 levels, no within-episode refill | 34.58 [32.78, 36.46] | 188.97 [172.17, 205.76] |
| Registered three-level replay | 3.05 [2.78, 3.33] | 22.78 [20.50, 25.29] |

T15 was unsupported. TWAP reached 33.74 hs CVaR95 at 5.65 hs mean, compared with W1c at 40.88 and 6.66. T16 was supported. Original BRACE reached 44.25 hs CVaR95 at 8.51 hs mean. All 10,000 paired bootstrap contrasts favored W1c against original BRACE. The 95% interval for W1c minus original BRACE was [−5.05, −1.78] hs. T17 shares the T15 result because validation selected TWAP. The analysis counted all three hypotheses for Holm adjustment and reports the duplicated comparison once.

At immediate refill, 151,756 of 427,176 child market orders reached beyond the three visible levels. Of the same orders, 78,588 reached beyond the ten recorded levels and used extrapolated liquidity. The denominator counts child market orders over the ten runs. The CSV also records how many parent episodes included each type of fill.

The frozen selection, every validation candidate, the full training curves (4,000 updates), per-seed depth counts and the side-by-side comparison with the other W1 policies are in [out/W1c](out/W1c/). The [test output](out/T15T17.json) includes both intervals and the bootstrap seed.

### Follow-up numerical audit

Section 2 records the failed G2 gate for the original simulator. A separate post-hoc audit applied the registered simulator’s per-level cash and inventory updates whenever a market order fit inside the visible queues at immediate refill. Over TWAP and ten original BRACE seeds, the largest absolute shallow-episode deviation was 0.00000382 hs against a tolerance of 0.0001 hs. All eleven policies passed. T1–T17 retain their specified pricing rules. The follow-up outputs and checker results are in [out/G2_audit](out/G2_audit/).
