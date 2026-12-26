# BRACE v4: the SNES correction as an overlay on the strongest schedules

Continues RESULTS.md (v3), which is checksummed and unchanged. Plans, hashed before their runs: PLAN_V4_overlay.md
(7e681aa0, 19 Dec 13:26), PLAN_V4b_robustness.md (cbcb5a0d, 20 Dec 22:39), PLAN_V4c_new_days.md (306d9932, 21 Dec 00:48),
PLAN_V4d_stress.md (cce2b4d7, 21 Dec 06:31; amendments 80c49f95, ed198b7b), PLAN_V5_nasdaq.md (840f9d8f, 21 Dec
15:03), PLAN_V6_benchmark.md (05e9e579, 21 Dec 16:15; amendments 98bfe592, 9dfdd5bd, 06488050, b22f507f, 39c2b8b1
(22 Dec 06:13), 508fc2d7 (25 Dec 00:23)).
Costs in half-spreads (hs); CVaR95 per run, averaged over seeds (and draws).

## 1. Planned tests (PLAN_V4_overlay.md): T18 and T19 not supported, T20 supported

| Test | Overlay | Data | CVaR95 overlay / schedule | Mean overlay / schedule | Holm p | Outcome |
|---|---|---|---|---|---|---|
| T18 | MMM + SNES (trained in the simulator) | fresh days, 3-level replay | 16.82 / 15.83 | 3.76 / 3.50 | 1.00 | **not supported, reversed** |
| T19 | MMM + SNES | 2025 days, 3-level replay | 30.22 / 24.45 | 3.73 / 3.08 | 1.00 | **not supported, reversed** |
| T20 | TWAP + SNES (trained on the recorded 10-level book) | fresh days, 10-level book, h = 0 | 33.41 / 33.74 | 5.58 / 5.65 | 0.004 | supported, small |

- X-A: all 10 seeds kept a correction, and each lowers MMM's CVaR95 in the validation simulator (28.19 to 25.79 on
  average). On recorded flow the same corrections raise it, also when buying (18.40 / 17.77 fresh; 30.21 / 28.42 in
  2025) and on the 10-level book (51.03 / 49.72).
- X-B: 3 of 10 seeds kept TWAP. Levels at slower refill: 39.53 / 39.85 (10 s), 94.64 / 94.92 (60 s), 189.25 / 189.30 (inf).
- All levels with intervals: out/V4/levels_v4.csv; selections: out/V4/selection.csv; tests: out/T18T20.json.

## 2. Robustness of T20 (PLAN_V4b, post hoc to v4): replicates, more than speed, not the lowest tail

Three new draws of the 107 fresh days (12,288 orders), real 10-level book, h = 0. Gate passed: the logged runs reproduce the
stored T20 costs within 3.0e-5 hs.

| Test | TWAP + SNES | Comparator | Holm p | Outcome |
|---|---|---|---|---|
| R1 | 35.03 | TWAP 35.41 | < 0.0001 | supported (all 3 draws, all 7 corrected seeds) |
| R2 | 35.03 | speed-matched clones 35.39 | < 0.0001 | supported |
| R3 | 35.03 | best of 15 schedules 34.92 (AC kT = 1, continuous orders) | 0.82 | **not supported** |

Means: TWAP + SNES 5.87, TWAP 5.93, that AC schedule 6.00. Post hoc, after R1-R3 (out/V4B_frontier_posthoc.json): at its own
CVaR95 over the four draws (34.62) TWAP + SNES costs 5.80 and the AC frontier 5.89, frontier regret -0.094 [-0.150, -0.057].

## 3. New days (PLAN_V4c): all three tests supported

The 97 IEX days of 2025 (Jan-Oct), never replayed on their 10-level book before; books and deep windows built after the plan
was hashed (all 16 G1 gates and all 3 window gates passed, difference 0). Three draws of 4,096 selling orders (12,288),
real 10-level book, h = 0. Levels (mean / CVaR95, hs):

| Policy | Mean | CVaR95 [95% interval] |
|---|---|---|
| TWAP | 6.50 | 58.41 [50.87, 68.06] |
| best AC schedule by tail (kT = 1, grid orders) | 6.67 | 57.28 [50.01, 66.52] |
| speed-matched clones | 6.49 | 58.37 [50.83, 68.01] |
| **TWAP + SNES (10 seeds)** | **6.09** | **54.19 [48.21, 61.45]** |

| Test | Result | Holm p | Outcome |
|---|---|---|---|
| S1 frontier regret D < 0 (15 schedules) | D = -0.584 [-1.284, -0.444]; CVaR95 below every schedule's in every resample, so D is taken at the frontier's low-risk end | < 0.0001 | supported |
| S2 CVaR95 below TWAP | 54.19 vs 58.41 | < 0.0001 | supported |
| S3 CVaR95 below the clones | 54.19 vs 58.37 | < 0.0001 | supported |

- All 7 corrected seeds are below TWAP on each draw; per-draw D: -0.61, -0.48, -0.80. Clones: D = -0.009 (on the frontier).
- The correction changes 1.5-5.7% of the orders. The gain sits in the tail: in every run at least 70% of the net gain
  comes from the 20 orders with the largest gains; in all 21 runs more days have a net gain than a net loss (27-63 vs 6-31).
- The overlay's training days (Dec 2025-May 2026) come after these days: out of sample in time, but earlier.
- Results: out/V4C_results.json, out/V4C/<draw>/.

## 4. Stress tests of the v4c result (PLAN_V4d_stress): all six tests supported

Plan cce2b4d7 (21 Dec 06:31), hashed after v4c and before any code; amendment 1 (80c49f95: the overlay sees its running
cost, so its path may change when pricing changes; the path gate covers only TWAP and the 14 schedules) and amendment 2
(ed198b7b: path tolerance 1e-6 -> 1e-4, because float32 rounding alone gives 3e-6), both hashed before any main run. Same 10
frozen overlays, 10 clones and 15 schedules as v4c; no training or selection. 2025: the same three draws (97 days, 12,288
orders); fresh: four draws of the 107 fresh days (16,384 orders). Settings:

- flat: every share beyond the 10 recorded levels fills one tick beyond level 10 (the cheapest any rule can price it), h = 0;
- thin / thick: depth beyond the record at 0.5x / 2x the A14 size, h = 0;
- h10 / h60 / hinf: A14 rule with refill half-life 10 s / 60 s / no refill;
- buy: mirrored books (bids and asks swapped, prices negated), h = 0. The overlays were trained on selling only.

Gates: mirrored books pass on all 7 draws (levels 1-3 identical, involution exact; rp_u25 and rp_fresh equal the existing
buy windows); the A14 rule reproduces the stored v4c costs exactly; TWAP and the 14 schedules keep their paths under
flat / thin / thick within 3.5e-6 hs; overlay paths change on 0-0.34% of orders; clones keep theirs.

Levels (mean / CVaR95 in hs; overlay CVaR95 with 95% day-bootstrap interval; best schedule = lowest CVaR95 of the 15):

| Setting | TWAP | best schedule | clones | TWAP + SNES | D [95% interval] |
|---|---|---|---|---|---|
| A14, h = 0 (v4c, S1-S3) | 6.50 / 58.41 | 6.67 / 57.28 (AC kT = 1, grid) | 6.49 / 58.37 | 6.09 / 54.19 [48.21, 61.45] | -0.584 [-1.284, -0.444] |
| **flat** (P1, P2) | 5.71 / 50.79 | 6.69 / 44.31 (AC kT = 3, grid) | 5.70 / 50.77 | **5.28 / 46.24** [41.03, 52.66] | **-1.074** [-1.591, -0.463] |
| thick | 6.07 / 54.43 | 6.70 / 52.13 (AC kT = 2, grid) | 6.07 / 54.41 | 5.65 / 50.05 [44.57, 56.80] | -1.050 [-2.000, -0.480] |
| thin | 7.36 / 67.08 | 7.46 / 66.62 (AC kT = 1, cont.) | 7.35 / 67.01 | 6.96 / 63.18 [56.37, 71.21] | -0.502 [-0.812, -0.311] |
| h10 | 7.93 / 65.39 | 8.03 / 64.05 (AC kT = 1, grid) | 7.92 / 65.34 | 7.51 / 61.23 [54.65, 69.06] | -0.526 [-0.745, -0.370] |
| **h60** (P3, P4) | 18.66 / 121.58 | 18.62 / 120.02 (AC kT = 1, grid) | 18.65 / 121.51 | **18.22 / 117.83** [105.07, 131.84] | **-0.398** [-0.590, -0.237] |
| hinf | 34.04 / 199.97 | 34.09 / 197.34 (AC kT = 3, grid) | 34.03 / 199.96 | 33.60 / 196.89 [180.26, 214.63] | -0.496 [-0.704, -0.294] |
| **buy** (P5, P6) | 6.43 / 56.93 | 6.66 / 55.44 (AC kT = 1.5, cont.) | 6.42 / 56.91 | **6.19 / 54.65** [49.42, 60.39] | **-0.470** [-0.868, -0.298] |
| fresh days, flat | 5.27 / 29.10 | 6.31 / 25.87 (AC kT = 3, grid) | 5.26 / 29.09 | 5.19 / 28.55 [27.08, 29.99] | -0.091 [-0.126, -0.067] |
| fresh days, buy | 5.81 / 35.63 | 5.88 / 35.18 (AC kT = 1, cont.) | 5.81 / 35.61 | 5.72 / 35.23 [32.97, 37.70] | -0.138 [-0.181, -0.085] |

| Test (2025 days) | Result | Holm p (6 tests) | Outcome |
|---|---|---|---|
| P1 flat: D < 0 | -1.074 [-1.591, -0.463] | < 0.0001 | supported |
| P2 flat: CVaR95 below TWAP | 46.24 vs 50.79 | < 0.0001 | supported |
| P3 h60: D < 0 | -0.398 [-0.590, -0.237] | < 0.0001 | supported |
| P4 h60: CVaR95 below TWAP | 117.83 vs 121.58 | < 0.0001 | supported |
| P5 buy: D < 0 | -0.470 [-0.868, -0.298] | < 0.0001 | supported |
| P6 buy: CVaR95 below TWAP | 54.65 vs 56.93 | < 0.0001 | supported |

- Every setting, every draw (29 setting-draw pairs): D < 0 with the whole 95% interval below zero. CVaR95 below TWAP with
  the interval below zero on 28 of 29; the exception is fresh buy, draw 4 (34.41 vs 34.57, interval up to +0.26).
- In every setting all 7 corrected seeds have both a lower mean and a lower CVaR95 than TWAP; the 3 others equal TWAP.
- Not the lowest tail everywhere: under flat pricing an AC schedule (kT = 3) has a lower CVaR95 than the overlay, in 2025
  (44.31 vs 46.24) and on fresh days (25.87 vs 28.55), at a higher mean (6.69 vs 5.28; 6.31 vs 5.19); on fresh buy AC kT = 1
  (continuous) is level with it (35.18 vs 35.23; mean 5.88 vs 5.72). There D is measured inside the frontier (reachable in
  95% of resamples for flat 2025 and in all for fresh flat). In the other six 2025 settings the overlay has the lowest CVaR95
  of the 25 policies.
- Clones stay on the frontier (2025: D between -0.012 and -0.005) except at slow refill: h60 +0.048 [0.013, 0.091], hinf -0.002
  [-0.005, 0.086]. Speed alone does not give the gain.
- Share of TWAP market orders that reach past the recorded 10 levels: 23% (h = 0, 2025), 26% (h10), 45% (h60), 58% (hinf),
  22% (buy), 20% (fresh flat). Slower refill makes the beyond-record rule matter more, not less.
- Results: out/V4E_results.json, out/V4E/<setting>/<draw>/; plans and amendments in the root; scripts v4d_*.py, depth.py.

Runs: logs/v4/jobs.txt, logs/v4b/jobs.txt, logs/v4c/jobs.txt, logs/v4d/jobs.txt. Deviations, technical only: the X-A jobs first queued on the DGX
were cancelled before they started (the plan says CPU cluster); the v4b evaluation was split into shards; four v4c deep-book
builds were moved to a node with more memory (one, GOOG, had been killed for memory before it wrote anything). v4d: the
first flat-rule code had a float32 bug (a 1e9-share level lost the depth below it); the code check caught it before any main
run, the code was fixed and the wrong outputs moved to out/V4E_quarantine_flat_float32_bug/; the code check that failed only on
the 1e-6 tolerance was rerun on the login node (about a minute) after amendment 2; evaluation shards got a 4 h limit and the
descriptive shards a lower priority, so the six tests ran first.

## 5. Second venue: Nasdaq (PLAN_V5_nasdaq): none of the three tests supported

Plan 840f9d8f (21 Dec 15:03), hashed before any Nasdaq book was built. The same ten frozen overlays (trained and selected
on IEX only), their speed-matched clones, TWAP and the 14 AC schedules, replayed on Nasdaq TotalView-ITCH ten-level books
of the 16 stocks (Meta as FB), 19 days 2019-2026 (20 ITCH days minus the early close 2025-11-28), three draws of 4,096
selling orders (rp_nq, b, c; seeds 61001-3), h = 0, extrapolation rule beyond the record. 11 of the 19 days are dates of
the main study's Nasdaq training / validation (the main study's simulators were calibrated there; the overlays never saw
Nasdaq). No training or selection.

Gates: G1 16/16 stocks (deep levels 1-3 equal the registered queues, difference 0); G2 3/3 draws (difference 0); G3: the
evaluator reproduces the stored IEX run exactly (n166). Read-back of the saved deep files (PLAN_V6 amendment 3): 14 of the
16 books read back exactly; NVDA (135 of 89 million rows) and TSLA (340 of 60 million) held wrong values (pages lost when
the memory-mapped books were written to the shared file system). Per amendment 4 both were rebuilt; the rebuilt books read
back exactly, and the deep windows and buy mirrors of all three draws rebuilt from them are bitwise identical to the ones
the runs used (no wrong row lies in a replayed window or starts an episode), so every run and number here stands.

Levels (mean / CVaR95 in hs, 95% day-bootstrap intervals; 12,288 orders):

| Policy | Mean | CVaR95 |
|---|---|---|
| TWAP | 3.61 [3.27, 3.93] | 30.48 [27.14, 33.91] |
| TWAP + SNES (10 seeds) | 3.61 [3.28, 3.93] | 30.57 [27.19, 34.06] |
| speed-matched clones | 3.60 [3.27, 3.92] | 30.48 [27.13, 33.91] |
| lowest-CVaR schedule: AC kT = 2, continuous | 4.08 | 27.32 |

Tests (seed 20261223, Holm over three):

| Test | Statistic | Holm p | Outcome |
|---|---|---|---|
| N1 D < 0 | D = 0.004 [0.001, 0.009] | 1.00 | **not supported** (D above 0) |
| N2 CVaR95 below TWAP | 30.57 vs 30.48 | 1.00 | **not supported** (reversed) |
| N3 CVaR95 below the clones | 30.57 vs 30.48 | 1.00 | **not supported** (reversed) |

- Per draw: D = 0.003 [-0.000, 0.008] (rp_nq), 0.010 [0.003, 0.019] (rp_nqb), 0.000 [-0.003, 0.008] (rp_nqc); the overlay's
  CVaR95 is at or above TWAP's on all three (30.66 / 30.59, 31.33 / 31.15, 29.72 / 29.70).
- Per seed (three draws): the three seeds that kept TWAP equal it (30.48); of the seven corrected seeds, one has a lower
  CVaR95 than TWAP (s4, 30.45), one the same (s0, 30.48) and five a higher one (30.50-31.14); means 3.605-3.639 against
  3.606 for TWAP.
- The clones lie on the frontier (D = -0.002 [-0.003, -0.000]).
- On these books 13.2% of TWAP's market orders reach beyond the ten recorded levels (the overlay: 13.3%).
- Urgency lowers the tail here: AC kT = 2 (continuous) has CVaR95 27.32 at mean 4.08.

Reading fixed in the plan: N2 not supported, so the correction learned on IEX does not transfer to Nasdaq; the positive
result is venue-specific (trained on IEX, holds on IEX). No retraining on Nasdaq follows (19 days cannot supply separate
training, validation and test days). Descriptive settings on Nasdaq (PLAN_V5; the v4d settings, same 12,288 orders, out/V5_results.json): the overlay is not
below the frontier in any of them.

| Setting | TWAP mean / CVaR95 | TWAP + SNES mean / CVaR95 | Clones CVaR95 | D overlay | D clones | Lowest-CVaR schedule |
|---|---|---|---|---|---|---|
| flat beyond the record | 3.41 / 29.09 | 3.41 / 29.16 | 29.09 | 0.003 [0.000, 0.008] | -0.002 [-0.002, 0.001] | AC kT = 3, cont.: 22.48 |
| h = 60 s | 12.41 / 61.53 | 12.41 / 61.55 | 61.51 | 0.035 [0.016, 0.057] | 0.036 [0.016, 0.057] | AC kT = 1: 60.63 |
| buying (mirrored books) | 3.39 / 29.79 | 3.40 / 29.88 | 29.79 | 0.004 [0.001, 0.009] | -0.003 [-0.003, -0.002] | AC kT = 3, cont.: 26.20 |

## 6. UrgencyBench (PLAN_V6_benchmark): B1 and B3 supported, B2 and B4-B10 not

Plan 05e9e579 (21 Dec 16:15), hashed before any book of its five new venues was built; amendments 98bfe592, 9dfdd5bd,
06488050, b22f507f (21 Dec), 39c2b8b1 (22 Dec 06:13: GPU runs only after gate G3c; it failed for adaptive policies, so
no GPU run is used), 508fc2d7 (25 Dec 00:23: runs made on AVX-only CPUs set aside and made again; second results store),
9e005bab (25 Dec 17:49: one buy-side group of such runs left without a reference by the scan; scan corrected). Eight
tasks, three draws of 4,096 selling orders each (12,288), primary setting h = 0 with the extrapolation rule; 68 methods
(22 in Tier A with clones, 46 in Tier B) and the 14 AC schedules; stress settings flat / h60 / buy for TWAP, the AC
grid, TWAP + SNES and its clones. Day bootstrap, 10,000 resamples, seed 20261224. Results: out/UB_results.json,
out/UB_leaderboard.csv, bench/LEADERBOARD.md.

Completion: every run of every tier and setting (11,109 runs); Tier B complete on all tasks.

CPU classes (out/UB_cpu_checks.json): 925 runs made on AVX-only nodes (n101-n112, Xeon E5-2630)
were set aside (quarantined, not deleted) and made again on AVX2/AVX-512 nodes: 886 after scan 2,
4 after scan 3 (3 runs of a paused job on n108 + 1 clone), 35 under amendment 7 (NQ-HO40 buy rp_ho).
Final scan: 12,264 stored runs, all within one float32 step of their draw's reference, no
disagreement with a logged host, no group without a reference. Check on n108 (G3d): TWAP and the overlay within
1e-4 hs per order; the overlay's clone off by up to 2.34 hs, 3,669 of 4,096 orders beyond 1e-3 hs.
One run behind B1-B10 (CRYPTO a14 core) was among those set aside and was made again before scoring.

TWAP + SNES on every task (mean / CVaR95 in hs; D with its 95% interval):

| Task | TWAP | Lowest-CVaR schedule | TWAP + SNES | Clones CVaR95 | D | Beyond record (TWAP) | Tests |
|---|---|---|---|---|---|---|---|
| IEX-25 | 6.50 / 58.41 | ac:1: 6.67 / 57.28 | 6.09 / 54.19 | 58.37 | -0.584 [-1.292, -0.444] | 22.8% | S1, S2 supported (V4C) |
| IEX-26 | 5.93 / 35.41 | acc:1: 6.00 / 34.92 | 5.87 / 35.03 | 35.39 | -0.094 [-0.153, -0.053] | 20.0% | R1 supported (V4B) |
| NQ | 3.61 / 30.48 | acc:2: 4.08 / 27.32 | 3.61 / 30.57 | 30.48 | 0.004 [0.001, 0.009] | 13.2% | N1, N2 not supported (V5) |
| NQ-HO40 | 2.01 / 18.86 | acc:3: 2.55 / 15.02 | 2.01 / 18.87 | 18.86 | 0.000 [-0.000, 0.001] | 2.2% | B5 not, B6 not |
| BX | 5.52 / 68.51 | acc:0.75: 5.54 / 68.38 | 5.31 / 68.11 | 68.21 | -0.229 [-0.324, -0.121] | 8.2% | B1 supported, B2 not |
| PSX | 4.60 / 51.73 | acc:1: 4.61 / 51.44 | 4.47 / 51.78 | 51.42 | -0.124 [-0.230, -0.042] | 7.4% | B3 supported, B4 not |
| CHIX | 1.45 / 11.65 | ac:3: 1.43 / 8.26 | 1.45 / 11.64 | 11.74 | 0.019 [-0.001, 0.066] | 0.0% | B7 not, B8 not |
| CRYPTO | -32.15 / 7870.58 | ac:3: -7.51 / 5086.60 | -36.04 / 8396.97 | 7937.71 | -3.88 [-19.92, 37.68] | 20.5% | B9 not, B10 not |

Tests B1-B10 (Holm over ten):

| Test | Task | Statistic | Holm p | Outcome |
|---|---|---|---|---|
| B1 | BX | D = -0.229 [-0.324, -0.121] | < 0.0001 | **supported** |
| B2 | BX | CVaR95 68.11 vs TWAP 68.51 | 1.00 | not supported |
| B3 | PSX | D = -0.124 [-0.230, -0.042] | 0.009 | **supported** |
| B4 | PSX | CVaR95 51.78 vs TWAP 51.73 | 1.00 | not supported |
| B5 | NQ-HO40 | D = 0.000 [-0.000, 0.001] | 1.00 | not supported |
| B6 | NQ-HO40 | CVaR95 18.87 vs TWAP 18.86 | 1.00 | not supported |
| B7 | CHIX | D = 0.019 [-0.001, 0.066] | 1.00 | not supported |
| B8 | CHIX | CVaR95 11.64 vs TWAP 11.65 | 1.00 | not supported |
| B9 | CRYPTO | D = -3.88 [-19.92, 37.68] | 1.00 | not supported |
| B10 | CRYPTO | CVaR95 8396.97 vs TWAP 7870.58 | 1.00 | not supported |

Reading fixed in the plan: the result is called venue-dependent if TWAP + SNES is below the frontier on fewer than
half of the tasks. It is below on exactly four of eight (IEX-25, IEX-26, BX, PSX), so that sentence does not apply. Below
TWAP's tail only on IEX (where it was trained); on BX and PSX below the frontier through a lower mean at TWAP's tail; on
NQ, NQ-HO40, CHIX and CRYPTO not below.

Leaderboard (descriptive, intervals not corrected across the 544 method-task cells): methods below the frontier per task:
IEX-25 1 (ov_twap_snes); IEX-26 1 (ov_twap_snes); NQ 0; NQ-HO40 0; BX 1 (ov_twap_snes); PSX 1 (ov_twap_snes); CHIX 5 (ac_lo@qrr, ac_lo_imb@qrr, brace_mean@qrr, cem@qr, imb@qrr); CRYPTO 6 (ac_cem@qr, ac_cma@qr, ac_ga@qr, ac_lo_imb@qrr, imb@qrr, ov_mmm_snes).
Clones below the frontier: TWAP + SNES's on IEX-25, IEX-26, NQ, NQ-HO40, BX, PSX (D -0.058 to -0.000); MOPO's on
IEX-25, IEX-26, NQ, NQ-HO40, BX (D -0.41 to -0.06; MOPO itself below on none): deterministic paths outside the AC family.

Stress settings (descriptive; TWAP + SNES D [95%]):

| Task | flat | h60 | buy |
|---|---|---|---|
| IEX-25 | **-1.074 [-1.592, -0.467]** | **-0.398 [-0.589, -0.239]** | **-0.470 [-0.877, -0.289]** |
| IEX-26 | **-0.088 [-0.127, -0.062]** | 0.020 [-0.004, 0.043] | **-0.108 [-0.175, -0.071]** |
| NQ | 0.003 [0.000, 0.008] | 0.035 [0.015, 0.056] | 0.004 [0.001, 0.009] |
| NQ-HO40 | 0.000 [-0.000, 0.001] | 0.030 [0.018, 0.041] | 0.002 [0.001, 0.006] |
| BX | **-0.482 [-0.630, -0.339]** | **-0.261 [-0.422, -0.129]** | **-0.221 [-0.304, -0.162]** |
| PSX | **-0.179 [-0.239, -0.117]** | **-0.172 [-0.273, -0.125]** | **-0.174 [-0.291, -0.089]** |
| CHIX | 0.019 [-0.001, 0.066] | 0.011 [0.001, 0.052] | -0.001 [-0.001, 0.000] |
| CRYPTO | -4.09 [-20.19, 37.91] | -4.63 [-20.65, 37.00] | 37.67 [4.99, 115.24] |

Below the frontier (bold) in 11 of 24: all three settings on IEX-25, BX, PSX; flat and buy on IEX-26; none on NQ,
NQ-HO40, CHIX, CRYPTO. CHIX: no order reaches beyond the recorded book, so flat equals the primary setting.

Integrity (out/UB_integrity.json): all 11,112 stored files pass (0 failed): they decode, have 4,096 rows,
finite costs, the right names and their counts. The counts.json of 188 runs had names on the GlusterFS brick that is down;
those runs were made again (out/UB_counts_repair.json): 125 reproduce the stored runs exactly, 43 within 1e-3 hs per order,
18 CRYPTO runs to float32 resolution only (at most 0.0078 hs on at most 6 orders; costs up to
73,713 hs; holdings within 1e-5; CVaR95 equal); their counts are in the fallback store. POV (NQ rp_nqb s0)
changed 1 order of 4,096 across CPU types and reproduced exactly on its own type. LNAC (Tier B, a recurrent policy with an
argmax over price levels) depends on the CPU model: re-runs of 3 of its runs on other models moved their means by up to
0.86 hs. Two LNAC runs (IEX-26 rp_fresh3 s0, NQ rp_nq s3; no logged host, no readable counts) were not reproduced on any of
four CPU families (Haswell, Broadwell, Skylake-SP, Ice Lake) and were replaced by re-runs on which three families agree
(stored means 16.43 and 10.46 -> 15.87 and 10.20; originals kept, out/UB_lnac_replacement.json); IEX-26 and NQ were
re-scored and only their LNAC entries changed (tests unchanged). Amendment 2's absolute 1e-3 hs tolerance is below float32
resolution for CRYPTO costs; this is reported, not changed.
