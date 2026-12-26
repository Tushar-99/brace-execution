# A13 results: the review's improvements, run (2026-11-27/28)

Plan fixed and hashed before any run: `PLAN.md` (sha256 1a2ca476..., 20:37:36 IST). Costs in half-spreads (hs) unless
marked bps; CVaR95 = mean of the worst ceil(5 %) orders; intervals 95 %. Scripts in `scripts/`, outputs in `out/`.

## Summary
1. **E5 confirmatory test, 107 never-used IEX days.**
   - **C1 supported.** The plain BRACE policy has a smaller tail than TWAP: CVaR95 −3.58 hs [−5.20, −2.18], Holm
     p < 0.001.
   - **C2 not supported.** It pays **+0.32 hs [+0.11, +0.52]** more than an Almgren–Chriss schedule of matching
     urgency (Holm p = 0.99).
   - Same verdicts in bps.
   - The adversarially trained `brace` shows no tail gain on these days.
2. **E1 risk-matched frontier, 11 replay sets.** Every BRACE policy lies above the classical schedule frontier, with
   intervals entirely above 0:

   | Policy | D (hs) | Dominated by |
   |---|---|---|
   | Plain BRACE policy | +0.21 [+0.08, +0.33] | AC κT = 3 (2.89 / 17.85 vs 2.97 / 19.97); some AC point on 11 of 11 sets |
   | BRACE + SNES | +0.11 [+0.08, +0.29] | continuous-order AC κT = 6 (3.29 / 15.16 vs 3.33 / 16.57) |
   | `brace` | +0.60 [+0.39, +0.77] | |

3. **E2: the tail gain is urgency.** Effective AC urgency of each policy's inventory path:

   | Policy | κT_eff | Note |
   |---|---|---|
   | Plain BRACE policy | 2.6 (1.35–3.89) | |
   | BRACE + SNES | 4.7 | the lowest tail |
   | `brace` | 1.6 | sends 30 % of the order as the forced final market order |
   | Same policy without the adversary | 0.0 | TWAP-like |

4. **E3: the adversary's direction is what counts.** A random perturbation of the same norm does nothing:
   - In simulation, the adversary lowers CVaR95 on 6 of 7 sets; the random perturbation on 0 of 7 (median share 3 %).
   - On replay: adversary − no adversary −2.51 hs [−4.73, −0.36], at +0.55 hs mean cost.
   - Still dominated by the KL-robust AC schedule (κT = 4).
5. **E4: the tail result depends on the replay's optimistic depth rule** (final, 11 sets).
   - 24–40 % of market orders exceed the visible 3 levels.
   - Pricing that overflow down a deeper book, rather than at one level-4 price, turns the plain policy's CVaR95 from
     −17.8 % to **+5.9 % versus TWAP** (BRACE + SNES: −31.8 % to +8.5 %).
6. **E6: a 10× PPO budget slides along the frontier.** Replay CVaR95 −2.36 hs, mean +0.31 hs; mean cost is not lower
   anywhere.
7. **E7: no BRACE variant beats the KL-robust AC schedule on tail.**
   - Reality check p = 0.99 (hs) / 1.0 (bps), with intervals over days and seeds.
   - After Benjamini–Hochberg, `brace` − `stack@qrr` CVaR95 is lower on 36 of 63 sets; on replay only the 2 held-out
     sets survive.
8. **Reproducibility and provenance.**
   - Replay reproduces exactly.
   - Simulator evaluations of neural policies are not bit-identical across GPU partitions: mean shifts 0.06–0.21 hs;
     common random numbers hold; schedules are exact.
   - Training is not reproducible run to run: 0.3–3.6 hs.
   - Fixed: code under git, `code_version()` repaired, environment frozen.

Predictions fixed in PLAN.md:

| Prediction | Result |
|---|---|
| E5 C1 supported | met |
| E5 C2 not supported | met |
| E2 κT_eff(`brace`) > κT_eff(`stack@qrr`) | met |
| E4 tail advantage shrinks with impact | met; it reverses |
| E2 clones reproduce ≥ 70 % | met: 123 % (plain), 96 % (SNES) |
| E3 random direction reproduces ≥ 50 % | **not met**: 3 % |

## Deviations from PLAN.md (none changes a test, a set or a decision rule)
- **E3/E6 training on the DGX B200** (torch 2.7.1), not the cluster GPUs.
  - Cluster gpuq was reserved until 07:13; DGX login worked again from 20:49.
  - All arms are trained on the same hardware, which is also the stored runs' hardware class.
- **E5 and the E2 clones moved to the DGX.**
  - From about 23:20 the cluster SLURM controller stopped launching any new job or job step ("I/O error writing
    script", "Error generating job credential"); only the HPC admins can fix this.
  - E5: CPU replay as planned, on 6 cores. The fresh windows were built by `scripts/fresh_windows.py`, a column-wise
    copy of `episode_windows` (same draws and arithmetic), because NVDA's 300 M events exceed the job's 24 GB.
  - The fresh-period tables were built inside an existing allocation on n171 (34 GiB array).
  - E2 clones run on the DGX MIG GPU after a device gate:
    - GPU replay of TWAP matches the CPU episodes within 3.1e-5 hs on 3 sets.
    - A GPU clone matches the CPU clone within 2.2e-6 hs.
- **Operational fixes, with no change to any analysis:**
  - CPU jobs were repacked into 12-CPU pools (the 50-job limit).
  - 42 E4 tasks failed on node n154 (venv interpreter unreachable) and were re-run elsewhere.
  - Reverse-order helper tasks were added for the slow sets.
- **The gate on simulator sets failed for neural policies** (re-evaluation on a MIG slice). Investigated and reported
  under reproducibility. It does not affect A13 contrasts, which are each evaluated within one environment and device.

## E1 Risk-matched urgency frontier (11 replay sets)
11-set averages (mean / CVaR95, hs):

| Schedule family | Points (κT or k: mean / CVaR95) |
|---|---|
| AC, discrete action grid (AC-MO) | 1: 2.64/22.82 · 2: 2.74/20.36 · **3: 2.89/17.85** · 4: 3.07/16.78 · 6: 3.22/16.58 · 8: 3.35/16.66 (saturates beyond 8) |
| AC, continuous market orders | 4: 3.02/16.64 · **6: 3.29/15.16** · 8: 3.46/14.57 · 12: 3.65/14.21 · 16: 3.74/14.16 |
| Compressed TWAP (Q/k per decision) | k = 4: 3.34/17.81 · 5: 3.17/19.12 · 6: 3.02/20.24 · 8: 2.78/22.33 |
| AC with passive children | its best: 3.10/22.13 (dominated) |

D = policy mean cost minus the frontier's cost at the policy's CVaR95. Two-way bootstrap, 4,000 resamples.

| Policy | Mean / CVaR95 | D vs AC-MO frontier, hs | D vs all schedules, hs | Sets with D > 0 / dominated | D vs AC-MO, bps |
|---|---|---|---|---|---|
| plain BRACE policy (10 seeds) | 2.97 / 19.97 | **+0.21 [+0.08, +0.33]** | +0.21 [+0.09, +0.36] | 11 / 11 | +0.46 [+0.21, +0.73] |
| BRACE + SNES (5) | 3.33 / 16.57 | +0.11 [+0.08, +0.29] | +0.11 [+0.08, +0.35] | 10 / 7 (10 / 10 vs all schedules) | +0.67 [+0.47, +0.91] |
| brace (5) | 3.24 / 22.81 | +0.60 [+0.39, +0.77] | +0.60 [+0.40, +0.78] | 11 / 11 | +1.37 [+0.95, +1.71] |

- Every one of the 10 plain-policy seeds lies above the AC-MO frontier (D +0.09 to +0.28 hs).
- On the 11-set average the plain policy is strictly dominated by the single schedule AC κT = 3: lower mean and lower
  tail.
- BRACE + SNES is dominated by continuous-order AC κT = 6: 3.29 / 15.16 against 3.33 / 16.57.
- Two consequences for the talk:
  - The talk's "tail risk below the schedules" holds only against TWAP and κT = 1 AC.
  - "BRACE variants span the frontier" does not hold in value terms.

## E2 Trajectories and effective urgency (logged re-evaluation of every run on the 12 replay sets; gates exact)

| Run | κT_eff (min–max) | Share left to the forced final order | First holdings after decisions 1–4 |
|---|---|---|---|
| TWAP | 0.00 | 0 | 0.90, 0.80, 0.70, 0.60 |
| calibrated AC (κT = 1) | 1.00 | — | 0.85, 0.75, 0.65, 0.55 |
| KL-robust AC (κT = 4) | 3.69 | — | 0.73, 0.45, 0.33, 0.22 |
| plain BRACE policy (10) | 2.64 (1.35–3.89) | 9 % | |
| BRACE + SNES (5) | 4.69 (4.56–4.76) | 1.8 % | |
| brace (5) | 1.59 (0.00–3.02) | 30 % | |
| stack@qrr, no adversary (5) | 0.00 | 12 % | |
| recurrent PPO (ppo_dr = ppo_mv) | 4.90 | — | 0.73, 0.45, 0.18, 0.06 (identical paths) |
| BRACE + MOPO (“first on cost”) | 0.37 | — | 0.90, 0.78, 0.69, 0.57 (TWAP-like) |

- The policies' tail ranks follow their urgency.
- The adversary raises urgency (prediction met), but `brace` still leaves 30 % of the order to the forced final market
  order.
### Clones
- A clone is a deterministic schedule that sells along the run's own mean holdings path, with continuous market orders
  on the same windows. Global clones (G, one path per horizon) are complete. 11-set averages, per run:

  | Policy | Share of its CVaR95 reduction vs TWAP the clone reproduces | Policy - clone, mean | Policy - clone, CVaR95 |
  |---|---|---|---|
  | Plain BRACE policy (10) | **102-212 % (mean 123 %)** | +0.06 to +0.14 hs | +0.07 to +1.67 hs |
  | BRACE + SNES (5) | 95-98 % | +0.07 hs | -0.19 to -0.41 hs |
  | brace (5) | 58-268 % | -0.05 to +0.08 hs | -0.26 to +2.08 hs |

- Prediction (the clone reproduces >= 70 % for the plain policy and BRACE + SNES): **met**.
- For the plain policy, a fixed schedule at its average speed is cheaper and has a smaller tail. Its state-dependent
  decisions add cost and no tail protection.
- BRACE + SNES gains a little from adaptivity: 0.2-0.4 hs of CVaR95 for 0.07 hs of mean cost. Even so, continuous-order
  AC with kappaT = 6 (3.29 / 15.16) dominates it.
- Per-stock clones (A, one path per stock and horizon; complete, 300 of 300) agree:
  - plain policy: share 100-166 % (mean 114 %);
  - BRACE + SNES: 95-98 %, with policy - clone CVaR95 -0.13 to -0.36 hs;
  - `brace`: 64-250 %.

## E4 Replay with a deeper book and persistent depletion (final, 11 sets)
11-set averages, hs. The registered replay row is from the study's episodes and E1.

| Replay | TWAP mean / CVaR95 | Plain BRACE policy, CVaR95 vs TWAP | BRACE + SNES vs TWAP | brace vs TWAP | D vs AC frontier: plain / SNES / brace |
|---|---|---|---|---|---|
| Registered (overflow at the level-4 price) | 2.62 / 24.31 | -17.8 % | -31.8 % | -6.2 % | +0.21 / +0.11 / +0.60 |
| Deep book, h = 0 | 3.25 / 27.58 | **+5.9 %** | **+8.5 %** | +40.6 % | +1.41 [+1.10, +1.77] / +2.36 / +3.20 |
| Deep book + depletion, half-life 60 s | 10.05 / 57.60 | -0.1 % | +13.8 % | +2.3 % | +1.08 [+0.47, +1.71] / +3.47 / +0.57 |
| Deep book + no replenishment (h = inf) | 20.21 / 106.73 | -1.2 % | -1.7 % | -2.3 % | -0.04 [-0.08, +0.03] / -0.04 / -1.31 |

- Share of market orders that go beyond the visible 3 levels (h = 0):

  | Policy | Share |
  |---|---|
  | TWAP | 24 % |
  | KL-robust AC | 25 % |
  | Plain BRACE policy (seed 0) | 26 % |
  | BRACE + SNES (seed 0) | 37 % |
  | brace (seed 0) | 40 % |

- The registered replay prices all of that overflow at one price, one level past the window.
- Walking the overflow down a deeper book of average visible size, with no persistent impact, removes the BRACE
  policies' tail advantage over TWAP and makes it a disadvantage. They stay above the AC frontier.
- Under persistent depletion all strategies converge.
- E4 changes only market orders (stated limitation). Passive-heavy `brace` therefore looks better at h = inf for a
  reason the model cannot judge.
- Rank agreement of the 32 policies with h = 0: h = 60 s, mean 0.50 and CVaR95 0.22; h = inf, -0.49 and -0.58.
- Reading: the real-flow tail result rests on an optimistic depth assumption; prediction met (the advantage shrinks
  and here reverses).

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

See RESULTS_A14.md for the A14 additions (registered 2026-11-28).
