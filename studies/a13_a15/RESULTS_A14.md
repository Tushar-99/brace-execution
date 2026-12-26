# A14 results: short-run additions (registered in PLAN_A14.md, sha 0ae60035, and PLAN_A14_amend1.md, sha 56f21449)

Costs are implementation shortfall in half-spreads (hs), with bps where stated; lower is better. CVaR95 is the mean of the
worst 5 % of orders. D is the risk-matched cost difference: the policy's mean minus the mean of the Almgren-Chriss (AC)
urgency frontier at the policy's CVaR95. D > 0 means classical urgency reaches the same tail more cheaply.

## Summary (all A14 runs complete, 2026-11-28 16:54 IST)

| # | Question | Answer |
|---|---|---|
| F4 | Does any of the 50 learned methods beat classical AC urgency on recorded flow? | **No** (0 of 50 after BH; 38 of 50 significantly above in hs, 46 of 50 in bps) |
| F7 | Is there a market scenario (20 fixed beforehand) where a BRACE policy beats AC at matched tail risk? | **No**. With falling prices the BRACE policies do worst |
| F7b | In the stress and unseen simulators? | **No** against all classical schedules; the apparent wins over market-order AC come from over-filled limit orders |
| F3 | Do BRACE + SNES's state-dependent decisions cut its tail beyond its speed on fresh days? (registered) | **Yes under the registered replay rule**: -1.30 hs [-1.86, -0.77], p < 0.0001, no mean cost. **Not seen under the deeper book** (post hoc) |
| F1 | Does C1 (plain policy's tail below TWAP on fresh days) survive a deeper book? (registered) | **No**: +39 % (h = 0), +5 % (h = 60). C1 is conditional on the depth rule |
| post hoc | Is BRACE + SNES below classical AC on fresh days? | **No**: it is on the continuous-AC frontier (D +0.22 [-0.27, +0.47]), not below it |
| F6 | Why does robustness act as urgency? | Theorem in the AC model: the KL-robust policy is a deterministic AC schedule whose urgency rises with the budget |

## F4 Frontier audit: does any of the study's methods beat classical urgency on recorded real flow? (exploratory)
The 64 stored methods are the 63 of the study plus the A10 control `stack@qrr`: 50 learned methods and 14 schedules.
Figures are 11-set averages against E1's AC frontier (12 AC schedules with market orders). Two-way bootstrap over days
and seeds (2,000), with Benjamini-Hochberg over methods.

| | hs | bps |
|---|---|---|
| Learned methods with D < 0 after BH | **0 of 50** | **0 of 50** |
| Learned methods with D > 0 after BH (classical urgency cheaper) | **38 of 50** | **46 of 50** |
| Learned methods beaten on both mean and CVaR95 by a single AC schedule | 45 of 50 | 47 of 50 |
| Learned methods with a point estimate D < 0 | 2: `mopo` -0.012 [-0.04, +0.03], `stack@qrr` -0.009 [-0.05, +0.04] | the same 2 |

- **The two "below the frontier" are statistical ties at the TWAP end.** `mopo` (2.61 / 24.92) and `stack@qrr`
  (2.61 / 25.70) are near-TWAP policies.
- **The low-tail learned methods all sit above the frontier**, by +0.11 to +0.27 hs. These are the evolution and hybrid
  methods with CVaR95 16.5-17.8, such as BRACE + SNES, A2C + GA and PPO + ARS. BRACE + SNES (16.57) is just below the
  smallest CVaR95 of the AC market-order grid (16.58, corrected 2026-11-28; an earlier note said 16.78), at a higher
  mean cost.
- **Where the main policies sit:**

  | Policy | D, hs [95 % interval] |
  |---|---|
  | Plain BRACE policy (`stack`) | +0.21 [+0.07, +0.33] |
  | `brace` | +0.60 [+0.38, +0.77] |
  | RAMBO-style adversary | +0.73 |
  | Double DQN, market orders (best on simulators) | +0.56 |

- **Ranking among robust and adversarial methods:** every method trained against an adversary or for robustness is above
  the frontier. In order of D: `brace_es` +0.09, `a4_es` +0.16, `stack_dr` +0.21, `brace_mean` +0.25, `a4` +0.28,
  `a3` +0.32, `brace_know` +0.47, `brace_lik` +0.52, `brace` +0.60, `rambo` +0.73.
- **`ppo_dr` and `ppo_mv` have identical values** (3.397 / 16.74, D +0.297): the duplicate baseline noted in the review.
- **Prediction met** (no method below the frontier after BH; most learned methods above).
- **Reading:** on recorded real order flow, none of the 50 learned execution policies in the study beats what an AC
  schedule of matching urgency achieves. The question is no longer whether BRACE beats TWAP. It is whether learned
  execution beats urgency, and in this benchmark the answer is no.

## F5 Clean-ups (done)
- **Docstrings** (git `bf933e8`): `itch.py` was already accurate, since v2 normalises per day (`aes_d`, `w_d`).
  `lobster.py` now states that in v2 it reads only the LOBSTER 2012 day. `cvar.py` now calls the dual update PI
  (configs/base.yaml `kd: 0.0`).
- **DGX environment:** saved to `provenance/pip_freeze_dgx_venv.txt` (Python 3.12.3, torch 2.7.1+cu128, numpy 1.26.4).

## F6 Theory (done; `THEORY_A14.md`, check `out/F6_theory_check.json`)
**Proposition.** In the AC model with Bachelier prices and linear temporary impact, the policy that minimises the worst
expected cost over a relative-entropy (KL) ball of budget eps is a deterministic AC schedule. Its urgency kappa T is
non-decreasing in eps, from TWAP at eps = 0 to immediate sale.

The proof combines Donsker-Varadhan duality with the result of Schied, Schoeneborn and Tehranchi (2010) that
CARA-optimal liquidation is deterministic.

- CVaR95 of a Gaussian cost is the same objective at eps = 2.13.
- Numerical check (N = 10): kappa T rises 0 -> 1.8 -> 3.9 -> 7.5 -> 16.1 -> 29.0 as eps goes 0 -> 0.01 -> 0.1 -> 0.5 ->
  2.13 -> 4. The robust schedule matches the mean-variance AC schedule to within 1e-7.
- In that model, adversarial training cannot beat an AC schedule of the right urgency. F4 is the empirical counterpart
  outside the model.
- The extension to BRACE's penalised rate adversary is a first-order heuristic (mean + sqrt(2 eps) x the cost spread
  the adversary can move), not a theorem.

## F7 Scenarios where Almgren-Chriss may fail (PLAN_A14_amend2.md, sha 1af2a0a8; discovery on the 11 old replay sets)
There are 20 scenario groups, fixed before any result. Each is the within-set low/mid/high third of one recorded-market
feature (volatility, price trend, bid depth, imbalance, activity, order size) or one of the two horizons. D is measured
against the AC-MO frontier evaluated on the same episodes. Two-way bootstrap (2,000), BH over 60 tests.

| Policy | Groups with D < 0 after BH | Groups with point D < 0 | Range of D across groups, hs | CVaR95 rank among 64 methods |
|---|---|---|---|---|
| Plain BRACE policy (`stack@qr`) | 0 of 20 | 0 | +0.10 to +2.11 | 14-33 |
| BRACE + SNES | 0 of 20 | 0 | +0.05 to +4.63 | 1-9 in 18 groups; 35 and 49 in rising-price groups |
| `brace` | 0 of 20 | 0 | +0.30 to +3.81 | 38-49 (4 and 7 in rising-price groups) |

- **No scenario found.** In every group, an AC schedule with market orders reaches the policy's tail at a lower mean
  cost, so nothing is carried forward to the fresh-day confirmation (registered rule).
- **Falling prices (seller's adverse case):** D is +1.94 for the plain policy and +3.81 for `brace`. These are the
  largest gaps, because both keep inventory late (`brace` leaves 30 % to the forced final order) while urgent AC
  schedules sell early. In the scenario a trading desk fears most, the BRACE policies do worst. BRACE + SNES, which sells
  fast, stays close (+0.13 [-0.05, +0.18]).
- **Thin books, high activity, high volatility:** BRACE + SNES has the lowest or near-lowest CVaR95 of the 64 methods.
  It is 1st in thin-book and mid-activity episodes and 3rd in high-volatility episodes. Within 0.1-0.2 hs of it are
  evolution hybrids that have no BRACE component, A2C + GA among them.
  - In 6 groups (high volatility, mid depth, low and mid imbalance, small orders, long horizon) its CVaR95 is lower than
    any AC market-order schedule, with a mean higher by +0.05 to +0.29 hs.
  - Against continuous-order AC this edge disappears overall (E1: continuous AC with kappaT 6 dominates it, 3.29 / 15.16).
    The scenario-level comparison with continuous AC was not registered.
- **Reading:** on recorded flow there is no market scenario among the 20 where a BRACE policy beats classical urgency
  at matched tail risk. What BRACE + SNES offers is a very low tail, shared with other evolution-tuned policies, bought
  with speed.

## F7b Stress and unseen simulators (amendment 2, descriptive)
- **Setup:** the AC-MO grid (12 schedules) plus TWAP and calibrated AC, evaluated on e9_hivol, e9_horizon (12-minute
  horizon), e9_size (0.6 % orders), e5_knn, e5_abm and e5_gen, on the DGX. On every set TWAP and calibrated AC reproduce
  the stored costs exactly (gate difference 0.0).
- **Reproducibility finding:** the same evaluation on the cluster GPUs (torch 2.1.2) fails the gate by 1.3-6.2 hs.
  Simulator evaluation is therefore not reproducible across these two software and hardware environments, even for
  deterministic schedules. This contradicts the design document's statement that it is bit-identical across GPU types.
  Outputs of that attempt: `out/S7_cluster_gpu_gatefail`.

D of the BRACE policies, in hs (order and seed bootstrap, 2,000), against two frontiers:

| Set | `stack` vs AC-MO | BRACE + SNES vs AC-MO | `brace` vs AC-MO [95 %] | `brace` vs all classical schedules (AC-MO + 14) | TWAP with limit orders vs AC-MO |
|---|---|---|---|---|---|
| e9_horizon | -0.28 | +0.02 | **-0.78 [-1.34, -0.17]** | +6.01 | -7.00 |
| e9_size | +1.39 | +0.87 | +0.16 | +23.95 | -23.79 |
| e9_hivol | +0.74 | +0.24 | +0.16 | +5.47 | -5.12 |
| e5_knn | +0.09 | +0.24 | +0.43 | +0.72 | n/a (POV -0.33) |
| e5_abm | +0.28 | +0.62 | +0.35 | +0.16 | n/a (OW -0.19) |
| e5_gen | +0.01 | +0.23 | +0.30 | +0.30 | n/a (OW -0.09) |
| 6-set average | +0.23 [+0.07, +0.39] | +0.16 [+0.03, +0.34] | -0.07 [-0.34, +0.15] | | |

- **Against market-order AC:** `brace` is on the frontier on average and below it on the 12-minute horizon. In e9_size,
  26 of 50 learned methods are below it after BH, among them `rambo`, `brace_es`, `brace_know`, `brace_mean`, `a3`, `a4`
  and `stack_dr`.
- **Against every classical schedule:** no learned method is below the frontier on the three e9 stress sets (point
  estimates). Classical limit-order schedules (TWAP with limit orders, POV, passive AC) beat market-order AC there by
  2-24 hs.
  - The simulators over-fill passive orders (TWAP's limit fill rate in the test week is 0.52 in the simulator against
    0.08 on replay).
  - So the stress-simulator "wins" over market-order AC reflect passive fills that real flow does not give. They are not
    evidence for adversarial training.
- **Leads only (point estimates, untested):** small margins below the full classical frontier on the unseen simulators.
  `brace_mean` (-0.11 knn, -0.13 gen), `brace_es` (-0.01 knn, -0.14 gen) and `a3`; also DQN hybrids on gen/abm. `brace`
  is never below it.
- **Reading:** the simulators do not offer a credible scenario where the BRACE policies beat classical execution. Where
  they appear to, simpler classical limit-order schedules do far better, for a reason (over-filled limit orders) that
  real flow contradicts.

## F3 Adaptive tail gain on the fresh days: confirmatory test H_A (PLAN_A14.md + amendment 1)
- **Design:** BRACE + SNES (`ppo_snes`, 5 seeds) against its cloneG. The clone is a deterministic market-order schedule
  that sells along the run's own mean holdings path, so it has the same speed.
- **Data:** four independent draws of 4,096 windows on the 107 never-used IEX days (`rp_fresh`, `rp_fresh2`-`rp_fresh4`,
  all complete; 16,384 orders per seed), registered replay rule.
- **Statistics:** bootstrap over the 107 days (shared by all draws) and seeds, 10,000 resamples; single primary test.

| | CVaR95: policy - clone | Mean cost: policy - clone |
|---|---|---|
| hs | **-1.30 [-1.86, -0.77], one-sided p < 0.0001: H_A supported** | +0.02 [-0.02, +0.06] |
| bps | -2.00 [-3.49, -0.61], p = 0.002 | +0.13 [+0.01, +0.25] |
| per seed, hs | -1.21, -1.65, -1.46, -1.17, -1.00 | |

Secondary, `rp_fresh` only (4,096 orders per seed):

| Policy | CVaR95: policy - cloneG [95 %] | Mean | Share of the tail reduction vs TWAP the clone reproduces |
|---|---|---|---|
| Plain BRACE policy (10) | +0.40 [-0.57, +1.25] | +0.12 | 94-211 % (mean 122 %): prediction (>= 70 %) met |
| BRACE + SNES (5) | -0.78 [-1.65, -0.15] | +0.06 | 82-94 % |
| `brace` (5) | **+1.03 [+0.25, +1.83]** (adaptivity worsens the tail) | +0.05 | 69-124 % |

- **Reading:** this is the first confirmed positive, mechanism-level result for the BRACE architecture. With the SNES
  correction, the policy's state-dependent decisions reduce its tail on genuinely new days by about 1.3 hs (about 8 % of
  its CVaR95), beyond what its speed alone gives, at no measurable mean cost.
  - The effect is larger than on the 11 old sets (-0.31).
  - The plain PPO-trained policy has no such gain.
  - The adversarially trained `brace` has a negative one.
- **Limits:**
  - The clone sends market orders only, so "adaptivity" here includes order placement as well as timing.
  - The test uses the registered replay rule. The deep-book sensitivity of the clone comparison was not registered.
  - Whether BRACE + SNES beats every classical schedule on the fresh days, including continuous-order AC, is checked
    post hoc below.

## Post hoc robustness checks (added after F3 and F1; not registered; run 2026-11-28 16:21-16:54)
**(a) Continuous-order AC on the fresh days (registered replay rule).** D against continuous AC (acc, 12 points), and
against all 31 schedules evaluated on `rp_fresh`:

| Policy | D vs continuous AC [95 %] | D vs all schedules | Beaten on mean and CVaR95 by | CVaR95 below every schedule (share of resamples) |
|---|---|---|---|---|
| Plain BRACE policy | +0.34 [+0.10, +0.54] | +0.33 | continuous AC kappaT 3 and 4, AC-MO kappaT 3 | 0 % |
| BRACE + SNES | +0.22 [-0.27, +0.47] | +0.22 | none | 2 % |
| `brace` | +1.06 [+0.71, +1.40] | +1.06 | 29 of 31 schedules | 0 % |

- **BRACE + SNES:** it is on the classical frontier (not dominated, D not different from 0). It does not have the lowest
  tail of all strategies on the fresh days: continuous-order AC reaches its CVaR95 in 98 % of resamples.
- **Plain policy:** classical urgency dominates it.

**(b) Does the confirmed adaptive gain (F3) survive the deeper book?** Measured on `rp_fresh` (one draw), h = 0,
BRACE + SNES minus its clone:

| | CVaR95 [95 %] | Mean [95 %] | Per seed (CVaR95) |
|---|---|---|---|
| cloneG | +0.22 [-2.34, +2.82], p(D < 0) = 0.58 | +0.24 [+0.06, +0.41] | +1.61, -3.84, +1.24, +0.19, +1.92 |
| cloneA | +0.30 [-2.24, +2.87] | +0.24 [+0.06, +0.41] | |
| Same draw, registered rule (F3 secondary) | -0.78 [-1.65, -0.15] | +0.06 | |

- **Reading:** under the deeper book the adaptive tail gain is not seen. The estimate is about 0 with a wide interval,
  and 4 of 5 seeds go the other way. BRACE + SNES also costs 0.24 hs more on average than its clone, because its larger
  market orders go beyond the visible book more often (51 % against TWAP's 37 %).
- The confirmed H_A therefore holds under the registered replay rule only. It is conditional on how orders beyond the
  visible book are priced, as C1 is.

## F1 Does C1 survive a deeper book on the fresh days? (registered sensitivity; 32 policies, 4,096 orders, 107 days)
CVaR95 minus TWAP, hs [95 %, days x seeds, 10,000]. The registered row is E5 (overflow priced at the level-4 price).

| Replay | TWAP mean / CVaR95 | Plain BRACE policy | BRACE + SNES | `brace` | Overflow share: TWAP / plain / SNES / brace |
|---|---|---|---|---|---|
| Registered rule (E5) | 2.96 / 22.61 | **-3.58 [-5.20, -2.18] (-16 %)** | -5.85 (-26 %) | +1.84 | n/a |
| Deeper book, h = 0 | 4.29 / 31.52 | **+12.40 [+8.39, +16.93] (+39 %)** | +18.15 (+58 %) | +34.98 (+111 %) | 37 / 41 / 51 / 51 % |
| Deeper book, h = 60 s | 15.11 / 98.78 | +4.66 [+1.71, +7.85] (+5 %) | +23.80 (+24 %) | +6.83 (+7 %) | 60 / 65 / 76 / 66 % |

- **Under the deeper book** (each set: plain / SNES / `brace`):
  - D against the AC points is +2.46 / +3.74 / +6.41 hs (h = 0) and +1.92 / +5.42 / +1.74 (h = 60).
  - Urgent AC is itself worse than TWAP: AC kappaT 4 has CVaR95 43.2 against TWAP's 31.5 at h = 0.
  - The results in bps agree.
- **Registered reading:** C1 depends on the replay's depth rule. The interval is above 0 at both h = 0 and h = 60, so
  the confirmed C1 must be stated conditionally: it holds when orders beyond the visible book fill at one level-4
  price, and reverses when they walk a deeper book. Prediction met (the advantage did not survive, as on the old sets).
- **Caveat that cuts the other way:** the fresh days are IEX, a small venue with thin displayed books. The deeper-book
  model extends each order down a book of IEX's own mean visible level size, which overstates the impact of an order
  that would in practice be routed across venues. The truth lies between the two rules. The policies' tail results
  rest on how the 37-51 % of their market orders that go beyond the visible book are priced.
- **Post hoc follow-up:** see the post hoc robustness checks section (done).

