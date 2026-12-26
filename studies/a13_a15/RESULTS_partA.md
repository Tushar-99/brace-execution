## E3 Does the adversary's direction matter? (simulator sets; DGX B200, all arms in one job)

Three arms, 5 seeds each, the study's config and budget: `brace_hw` (the study's adversary, retrained), `brace_rand`
(adversary replaced by a fixed random direction with the stored adversary's norm path), `stackqrr_hw` (no adversary).
CVaR95 in hs, seed means; differences with seed-bootstrap 95 % intervals (5 vs 5, 10,000).

| Simulator set | adv | rand | none | adv - none | rand - none | adv - rand | rand's share of adv's reduction |
|---|---|---|---|---|---|---|---|
| v2_test | 56.04 | 64.49 | 65.89 | -9.86 [-14.62, -5.35] | -1.40 [-8.37, +5.44] | -8.45 | 0.14 |
| v2_oot | 31.39 | 33.30 | 34.04 | -2.66 [-4.10, -1.20] | -0.74 [-2.76, +1.25] | -1.91 | 0.28 |
| v2_heldout_test | 96.24 | 114.78 | 115.61 | -19.37 [-31.99, -7.13] | -0.84 [-17.01, +15.04] | -18.53 | 0.04 |
| v2_heldout_oot | 49.52 | 60.43 | 59.89 | -10.37 [-18.60, -3.37] | +0.54 [-9.60, +10.72] | -10.91 | -0.05 |
| e9_hivol | 59.45 | 69.09 | 69.36 | -9.91 [-13.68, -6.01] | -0.26 [-6.66, +5.98] | -9.64 | 0.03 |
| e9_horizon | 55.52 | 72.10 | 72.58 | -17.05 [-22.79, -12.08] | -0.48 [-8.78, +7.33] | -16.57 | 0.03 |
| e9_size | 133.88 | 128.01 | 127.90 | +5.98 [-3.06, +14.62] | +0.11 [-4.12, +3.78] | +5.87 | 0.02 |

- adv - none CVaR95: below 0 on 6 of 7 sets, above on none. rand - none: no set differs. Median share of the adversary's
  reduction reproduced by the random direction: **0.03** (prediction was >= 0.50: **not met**). In simulation the tail
  effect comes from the adversary's direction, not from perturbing the simulator.
- Mean cost, adv - none: lower on 3 sets, higher on 1 (v2_oot +0.98 [+0.45, +1.60]), as in A10.
- Retraining is not reproducible: `brace` seed 0 retrained on the same hardware class gives 0 % identical orders and mean
  costs 0.3 to 3.6 hs away from the stored run (v2_heldout_test -3.56, v2_heldout_oot -3.48).

## E7 Statistical re-analysis of stored results

Two-way bootstrap (21 trading days resampled within period and seeds resampled within method; 4,000), 11-set average.

| Contrast | Mean, hs | CVaR95, hs | Per-stock CVaR95, hs | CVaR95, bps |
|---|---|---|---|---|
| plain BRACE policy - TWAP | +0.35 [+0.24, +0.49] | -4.34 [-5.71, -3.03] | -3.53 [-4.41, -2.45] | -6.58 [-8.15, -4.93] |
| BRACE + SNES - TWAP | +0.71 [+0.57, +0.84] | -7.74 [-8.41, -7.01] | -6.27 [-6.43, -5.65] | -9.98 [-10.91, -8.72] |
| plain BRACE policy - KL-robust AC | -0.10 [-0.22, +0.01] | **+3.19 [+1.87, +4.52]** | +2.62 [+1.60, +3.54] | +3.79 [+2.35, +5.31] |
| BRACE + SNES - KL-robust AC | **+0.26 [+0.22, +0.30]** | -0.21 [-0.45, +0.03] | -0.13 [-0.25, +0.05] | +0.40 [-0.05, +0.93] |
| brace - stack@qrr | +0.63 [+0.44, +0.79] | -2.89 [-5.98, +0.49] | -2.29 [-4.68, +0.69] | -1.99 [-6.61, +3.11] |
| brace - KL-robust AC | +0.17 [-0.02, +0.36] | +6.03 [+2.93, +9.52] | +4.99 [+2.43, +7.78] | +9.29 [+4.79, +14.60] |

- White's reality check, 19 BRACE-stack variants: against TWAP the best variant (BRACE + SNES) is better, p < 0.001
  (17 of 19 better). Against the KL-robust AC, **none is significantly better** (hs: best gain +0.21, p = 0.99;
  bps: 0 of 19 better, p = 1.0).
- The A8 benchmark with pairwise Wilcoxon tests over the 24 ranked sets (Holm), `brace` against: KL-robust AC, worse on
  mean (lower on 6 of 24, p_Holm = 0.004) and on CVaR95 (lower on 2 of 24, p_Holm = 0.0003); Double DQN market orders,
  worse on mean (2 of 24, p_Holm < 1e-5); against `stack`, calibrated AC and TWAP no difference after Holm (CVaR95 vs
  TWAP: lower on 16 of 24, p = 0.015, p_Holm = 0.06).
- `brace` - `stack@qrr` per set with Benjamini-Hochberg over the 63 sets that hold both: CVaR95 lower on 36, higher on
  0 (nominal 40 / 1); mean lower on 20, higher on 24. On replay only the two held-out-stock sets survive.

## E8 Simulator-replay agreement (63 methods, 11 matched pairs)
Spearman of method means: -0.79 to +0.84, negative on 4 of 11 (hs; bps -0.73 to +0.79, negative on 4). Spearman of
CVaR95: +0.77 to +0.96 (bps +0.76 to +0.98). Pearson: means -0.71 to +0.74, CVaR95 +0.38 to +0.97. Confirms the study:
simulators order tail risk, not mean cost.

## Reproducibility diagnostics
- Replay: every re-evaluated stored run (schedules and neural policies, 12 sets) reproduces its stored per-order costs
  within float32 rounding (largest 2.3e-5 hs, cross-node).
- Simulator sets, DGX: common random numbers hold (the same three policies in two orders: 100 % identical orders).
  Schedules reproduce the stored v2_test episodes exactly (TWAP, calibrated AC: 100 %). Neural policies do not: the
  stored `brace` s0 episodes (full B200) and a re-evaluation on a 1g MIG slice differ on every order (mean +0.06 hs);
  `stack@qrr` s0 on 99.8 % (mean -0.21 hs). The same in both code versions (v2 and current), and the re-evaluation is
  identical across fresh processes: GPU arithmetic of the network on a different GPU partition, not code or ordering.
  The study's statement that simulator evaluation is bit-identical across GPU types holds for schedules only.
  Registered H8 (two schedules) is unaffected.
- Training: not reproducible run to run (E3 above).
- Provenance: code snapshot sha256 686b75df8bc4c1a4f6e7b4d6e4a5d57d0c5a3e8fd3ce3476d78e9ae0d0beb571; git commits 8d5eac7
  (snapshot) and 425a574 (`code_version()` fix); every A13 training record now carries a code stamp (src-0e76e11124).

### E3 on recorded real flow (11 replay sets, two-way bootstrap over days and seeds)
| | CVaR95, hs | Mean, hs |
|---|---|---|
| adv (brace_hw) | 21.34 | 3.19 |
| rand (brace_rand) | 23.92 | 2.70 |
| none (stackqrr_hw) | 23.84 | 2.64 |
| adv - none | -2.51 [-4.73, -0.36] | +0.55 [+0.45, +0.65] |
| rand - none | +0.08 [-1.79, +1.88] | +0.06 [-0.03, +0.15] |
| adv - rand | -2.58 [-4.92, -0.18] | +0.50 [+0.37, +0.62] |

The adversary's tail effect is real and specific to its direction on real flow too, and it is paid for in mean cost.
The adversarially trained policy (3.19, 21.34) is still dominated by the KL-robust AC schedule (3.07, 16.78).

## E6 Training budget x10 (PPO stack, 3 seeds each, DGX)
| | Mean, hs | CVaR95, hs |
|---|---|---|
| replay, 11 sets: 200 - 20 iterations | +0.31 [+0.20, +0.44] | -2.36 [-4.71, -0.79] |
| v2_test simulator | +0.36 [+0.21, +0.53] | -2.31 [-5.36, -0.63] |
| v2_oot simulator | +0.92 [+0.54, +1.41] | +0.23 [-0.46, +0.64] |

Ten times more training does not lower the mean cost anywhere; it makes the policy sell faster (smaller tail, higher
mean): a move along the cost-tail frontier, not an improvement of it. The default budget does not hide a better PPO.

## E5 Confirmatory test on fresh, never-used days (107 IEX trading days, 2026-06-15 to 2026-11-13)
16 stocks, 4,096 episodes, none of the 107 days dropped (no early close); windows built on the DGX with the study's
draws (column-wise builder, identical arithmetic); CPU replay as planned. Two-way bootstrap (days and seeds), 10,000.

| Policy | Mean, hs | CVaR95, hs | C1: CVaR95 - TWAP | C2: D against the AC urgency frontier |
|---|---|---|---|---|
| TWAP | 2.96 | 22.61 | | |
| AC kappaT 1 / 2 / 3 / 4 / 6 | 2.99 / 3.11 / 3.29 / 3.49 / 3.64 | 21.29 / 19.34 / 17.45 / 17.42 / 17.31 | | |
| **plain BRACE policy** (10 seeds), confirmatory | 3.46 | 19.03 | **-3.58 [-5.20, -2.18]**, Holm p < 0.001: **C1 supported** | **+0.32 [+0.11, +0.52]**, Holm p = 0.99: **C2 not supported** |
| BRACE + SNES (5), secondary | 3.74 | 16.76 | -5.85 [-7.24, -4.61] | +0.10 [-0.08, +0.52]; CVaR95 below the grid-AC minimum (17.31) in 91 % of resamples |
| brace (5), secondary | 4.02 | 24.45 | +1.84 [-2.15, +5.88] | +1.06 [+0.70, +1.40] |

In bps the confirmatory verdicts are the same: C1 -3.94 bps [-7.36, -1.03] (Holm p = 0.004, supported), C2 D = +1.39
bps [+0.64, +2.08] (not supported); BRACE + SNES D = +2.12 bps [+1.32, +2.82].

Reading: on genuinely new data the plain BRACE policy does have a smaller tail than TWAP, but it pays 0.32 hs more mean
cost than an Almgren-Chriss schedule of matching urgency: the classical frontier dominates it. BRACE + SNES reaches a
tail just below what the discrete-grid AC reaches, at about the frontier's cost in hs, and is dominated in bps. The
adversarially trained policy has no tail advantage on these days and sits far above the frontier. Both predictions
(C1 supported, C2 not) were met.
