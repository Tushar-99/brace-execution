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
