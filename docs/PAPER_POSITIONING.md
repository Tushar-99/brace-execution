# BRACE v2: what holds, what does not, and how to frame the paper

Status: 22 Nov 2026, ~10:00 IST. Main study, A6–A11 complete; A12 complete for Nasdaq-40, CHI-X and IEX, main-study
A12 complete on all four datasets (22 Nov 20:34; combined report results/v2/A12.md). Costs are implementation shortfall in
half-spreads (hs), lower is better; CVaR95 = mean of the worst 5 % of orders; intervals are 95 % (seed-bootstrap unless
stated). Every number below is copied from the reports listed in section 6.

---

## 1. Bottom line

The registered hypotheses of the main study are mostly **not supported**, and BRACE is **not** a cheaper execution
policy than PPO or the calibrated Almgren–Chriss (AC) schedule on real recorded order flow. That cannot be framed away.

But the study has two results that are consistent, large, replicated, and close to mechanism-level:

1. **BRACE's adversary buys tail protection, not lower average cost.** Against the identical training without the
   adversary (PPO on BRACE's own simulator, `stack@qrr`), BRACE has a lower CVaR95 on almost every simulator set and
   never a clearly higher one outside a single LOBSTER set. It pays for this with a higher mean cost on real-data
   replay. The trade-off replicates on 2 of 3 further datasets and survives the fill recalibration (A12 Q6 met on 3
   of 4 datasets, including the main study).
2. **Simulators misprice passive (limit-order) execution, and that distorts method rankings.** Limit-order strategies
   look best in calibrated simulators and are among the worst on replayed real order flow. Simulators over-fill
   resting orders. Calibrating the fill rate fixes the fill numbers on 2 of 4 datasets (on the main study it holds on
   the training days but not on the 2025 test period), and the ranking problem remains.

> **Superseded for the paper itself (22 Nov):** the paper has an accepted abstract, so frame it as in
> `docs/PAPER_ABSTRACT_ALIGNMENT.md` (BRACE's three components and three evaluation axes, same evidence). The
> stress-test framing below remains a fallback.

**Fallback framing:** an honest, pre-registered, multi-venue **stress test of simulation-trained execution
policies**, with three contributions:
- (a) a replay-based evaluation methodology with exactness checks;
- (b) the robust-RL finding: adversarial training is tail insurance, not a cost reducer;
- (c) the sim-to-real finding: passive fills are the weak point of LOB simulators.

The negative registered results become evidence for (b) and (c) instead of a failure of the paper.

---

## 2. Scorecard

### 2.1 Registered hypotheses (main study, confirmatory)

| Test | Claim | Result | Verdict |
|---|---|---|---|
| H_DR | Day-randomised PPO cheaper than PPO | better on 0 of 6, worse on 0 (all intervals contain 0) | not supported |
| H8 | AC with passive child orders + imbalance gate cheaper than AC, more so on active stocks | better on 4 of 6, **worse on 1** (later test mean +0.50 [+0.12, +0.89]); activity correlation −0.20 [−0.64, +0.32] | not supported |
| R1 | (N25 stage D) calibrated AC cheaper than PPO | AC **worse** on 5 of 6 (test mean +1.10 [+0.99, +1.20]) | not replicated in the simulator |
| R2 | (original BRACE C3) BRACE transfers better than PPO | 4 of 4 inconclusive; point estimates all against BRACE (+0.08 to +0.53 hs) | not supported |

### 2.2 Descriptive, main study

- PPO→ES hybrid vs PPO: better on 3 of 6, worse on 1 (later test +0.98).
- Day-level IQM (normalised per task): AC + CEM correction −0.170 and PPO→ES −0.164 are the best. BRACE is −0.051, roughly AC with an imbalance gate.
- BRACE's position among 63 methods in the simulators:
  - 8th on the December test (BRACE − AC −1.43 [−1.69, −1.16]; BRACE − PPO −0.33 [−0.61, −0.03]);
  - 7th on high volatility (BRACE − PPO −0.57 [−1.00, −0.17]);
  - 10th on the longer horizon;
  - 47th on held-out stocks;
  - 60–61st on IEX, CHI-X and crypto (IEX test: BRACE − AC +6.83 [+2.95, +10.71]).
- Average rank over the 24 benchmark sets: 43.1 of 63.
- Risk-budget control: no method meets any budget level (0 %).

### 2.3 A9: replay of recorded order flow (exploratory)

- **Replay checks pass on all 12 sets.** With no order, the replayed book matches the recorded state with 0 mismatches. Market-order TWAP cost matches a direct computation to ≤1.2e-5 hs.
- **Average rank over the 11 replay sets:**

| Method | Average rank |
|---|---|
| TWAP / VWAP / ambiguity-averse AC | 10.9 |
| AC | 16.2 |
| PPO | 23.6 |
| AC with passive child orders | 26.7 |
| DDQN placement | 33.5 |
| BRACE | **44.0** |
| TWAP with limit orders | **60.5** |

- **The simulator's ranking reverses on replay:**
  - AC is cheaper than PPO on replay on all three Nasdaq primary sets (test 3.44 vs 3.80, later 2.58 vs 3.12, held-out 3.67 vs 4.16), while the simulator ranks PPO above AC. The N25 stage-D claim (R1) therefore holds on replay, not in the simulator.
  - TWAP with limit orders is the cheapest method on the simulator test set (6.94 hs) and 60th of 63 on replay.

### 2.4 A10: BRACE's adversary isolated (exploratory)

BRACE minus PPO trained on BRACE's simulator (`stack@qrr`), counting sets by where the 95 % interval lies:

| Block | CVaR95: BRACE lower | CVaR95: BRACE higher | Mean: BRACE lower | Mean: BRACE higher |
|---|---|---|---|---|
| Primary (3) | 3 | 0 | 2 | 1 |
| NFK 2006 grid (4) | 4 | 0 | 3 | 0 |
| Perturbations (6) | 6 | 0 | 6 | 0 |
| Shifts (3) | 2 | 0 | 2 | 0 |
| Day sets (16) | 16 | 0 | 7 | 0 |
| Unseen simulators (3) | 1 | 0 | 0 | 3 |
| Markets (6) | 1 | 0 | 0 | 4 |
| LOBSTER 2012 (5) | 0 | 1 | 0 | 4 |
| **Replay (11)** | **3** | **0** | **0** | **9** |

- Typical CVaR95 magnitudes: test −17.5 hs, held-out −33.4, high volatility −20.5, longer horizon −22.8.
- On replay the mean-cost penalty is +0.5 to +1.0 hs.
- Ablations: the likelihood-only and impact-only variants are mostly indistinguishable from BRACE. The mean-cost adversary is cheaper than BRACE on the NFK grid (4 of 4).
- Fill diagnostics reproduce the stored costs (535 of 540 files exactly; 5 at float rounding).
- Limit-order share vs cost minus AC: Spearman −0.02 [−0.19, +0.16], so passive share alone does not explain BRACE's gap.

### 2.5 A11: per-dataset replication, train and test inside each dataset (exploratory; predictions fixed in advance)

| Prediction | IEX | CHI-X | Nasdaq-40 |
|---|---|---|---|
| P1 BRACE − `stack@qrr` mean below 0 on ≥5 of 6 perturbation sets | not met (0 of 6) | not met (0 of 6) | not met (0 of 6) |
| P2 BRACE − `stack@qrr` CVaR95 below 0 on more of 13 sets than above | **met** (11 below, 0 above) | not met (0 below, 5 above) | **met** (12 below, 0 above) |
| P3 BRACE − AC below 0 on ≤1 of 4 replay sets | met (0 of 4) | not met (2 of 4, by −0.02 and −0.04 hs) | met (0 of 4) |
| P4 BRACE's limit fill rate lower on replay than in the simulator | not evaluable (no limit orders posted) | **met** (0.299 vs 0.318) | **met** (0.216 vs 0.449) |
| P5 BRACE trained on the dataset cheaper than Nasdaq-trained BRACE on ≥3 of 4 primary sets | **met** (4 of 4) | **met** (4 of 4) | **met** (3 of 4) |

### 2.6 A12: fill-calibrated simulators + trade-through replay rule (exploratory; predictions fixed in advance)

Each dataset is reported from its copy of record. The DGX was unreachable, so the cluster finished the work. Trainings per dataset:
- Nasdaq-40: 148 on the DGX, 118 on the cluster;
- CHI-X: 139 on the DGX, 127 on the cluster;
- IEX: 90 on the DGX, 176 on the cluster.

| Prediction | Nasdaq-40 | CHI-X | IEX |
|---|---|---|---|
| Q1 `twap_l1` fill, simulator / replay within 1/1.5–1.5 | **met** (0.272 / 0.204 = 1.34) | not met (0.198 / 0.330 = 0.60) | **met** (0.118 / 0.122 = 0.96) |
| Q2 calibrated BRACE cheaper than source BRACE, ≥3 of 4 trade-through replay sets | not met (**above** 0 on 4 of 4) | not met (above on 2, ~0 on 2) | met (4 of 4) |
| Q3 same, original replay rule | not met | not met | met (4 of 4) |
| Q4 calibrated BRACE − AC below 0 on ≥2 of 4 trade-through sets | not met (above on 4 of 4) | not met (1 below, 1 above) | not met (above on 4 of 4) |
| Q5 simulator–replay rank agreement (64 methods) higher after calibration | not met (0.70 vs 0.80) | met (−0.49 vs −0.61) | met (0.62 vs 0.44) |
| Q6 calibrated BRACE − `stack@qrr` CVaR95 below 0 on more of 13 sets than above | **met** (13 below, 0 above) | not met (0 below, 0 above) | **met** (12 below, 1 above) |

Context for reading the A12 table:
- **Calibration strength (median eta per family, 1 = no change):**
  - Nasdaq-40: strong (0.27–0.61 on 5 of 8 families).
  - CHI-X: moderate (0.54–0.75 on 3 of 8).
  - IEX: none (1 on all 8; IEX's simulators already filled less than the trade-through replay).
- **IEX's calibration is weak but not zero** (corrected 23 Nov). The median eta is 1 for every family, but one of the 12 QR-R training stocks, BRACE's own training family, gets eta = 0.07 (and one QR stock 0.9). Calibrated BRACE is 0.11–0.15 hs cheaper than the source BRACE. The hardware replication measures retraining variation directly: BRACE on IEX moves by about 0.02 hs between DGX and cluster training. So the IEX gain is **not** retraining noise; it plausibly comes from that one recalibrated stock. Report it as a small, single-stock effect. (An earlier version of this file called IEX a placebo; that was wrong.)
- **The trade-through rule barely matters for the source policies.** Median cost change ≈ 0.00 hs, and the rank agreement with the original rule is 0.77–1.00.

### 2.7 A12 main study (verdicts final 22 Nov 18:57; all trainings on the cluster except 3)

Calibration was strong: median eta qr 0.51, qrr 0.70, hawkes 0.38, sdhawkes 0.23, mdqr 0.38, knn 0.23, abm 0.69,
gen 1. On the training days it hits the target. The L1 probe fill went from 0.37 to 0.21 (QR) and from 0.34 to 0.20
(QR-R), against a replay target of 0.22.

| Prediction | Main study |
|---|---|
| Q1 `twap_l1` fill, simulator / replay within 1/1.5–1.5 | **not met**: 0.385 / 0.110 = **3.5** on the 2025 test period |
| Q2 calibrated BRACE cheaper than source BRACE (trade-through) | not met: no clear difference on 4 of 4 (median +0.17 hs) |
| Q3 same, original replay rule | not met: no clear difference on 4 of 4 (+0.16 hs) |
| Q4 calibrated BRACE − AC below 0 on ≥2 of 4 | not met: **above** 0 on 4 of 4 |
| Q5 simulator–replay rank agreement higher after calibration | not met: **−0.74 vs −0.62** |
| Q6 calibrated BRACE − `stack@qrr` CVaR95 below 0 on more of 13 sets | **met** (11 below, 0 above) |

Reading:
- **The calibration does not carry over time.** It is fitted on the 2019–2021 training days, where it is accurate.
  The 2025 test-period simulator of the 16 large stocks still fills 3.5× more than the replay. Nasdaq-40 uses the
  same days and passes Q1 (1.34), so the effect depends on the stocks.
- **On the primary dataset the simulator ranks the 64 methods roughly opposite to real flow,** both before (−0.62)
  and after (−0.74) calibration. This is the strongest evidence for the ranking-reversal finding.
- **Tail insurance holds on the primary dataset after calibration** (Q6).
- **Across all 64 methods, the calibrated retraining makes more methods costlier than cheaper on the trade-through
  replay sets:** 30 mostly costlier, 9 mostly cheaper, median +0.02 hs (final).

**A12 over all four datasets:**

| | Main | Nasdaq-40 | CHI-X | IEX | Met |
|---|---|---|---|---|---|
| Q1 | no | yes | no | yes | 2 of 4 |
| Q2 | no | no | no | yes | 1 of 4 (IEX: plausibly one recalibrated QR-R stock) |
| Q3 | no | no | no | yes | 1 of 4 |
| Q4 | no | no | no | no | 0 of 4 |
| Q5 | no | no | yes | yes | 2 of 4 |
| Q6 | yes | yes | no | yes | 3 of 4 |

---

## 3. Good results: what you can defend in front of a hostile reviewer

**G1. Adversarial training is tail insurance: the strongest claim in the study.**
- **Isolated cleanly.** A10's `stack@qrr` control has the same simulator, seeds, network and budget as BRACE, without the adversary.
- **Consistent in the simulator:** CVaR95 is lower on 35 of 50 simulator sets and higher on 1.
- **Large:** 17–33 hs on the primary, held-out and shift sets.
- **Replicated:** A11 P2 is met on IEX and Nasdaq-40, and A12 Q6 again on the calibrated main study (11 of 13), Nasdaq-40 (13 of 13) and IEX (12 of 13).
- **Honest boundary:** the tail benefit mostly disappears on replay (3 of 11 sets), and CHI-X does not show it (P2: 5 sets the other way).
- **Defensible statement:** "the constrained adversary reliably lowers simulated tail cost at a mean-cost price; the protection does not transfer reliably to replayed real order flow."

**G2. The simulator/replay ranking reversal: the most useful finding for the field.**
- Limit-order strategies are flattered by simulators: TWAP with limit orders is cheapest in the simulator, 60th of 63 on replay.
- Simple schedules (TWAP, VWAP, AC) top the replay ranking. The simulator ranks PPO above AC; replay ranks AC above PPO on all three Nasdaq primary sets.
- The mechanism is measured, not guessed. Fill rates on replay are below the simulator's (P4: Nasdaq-40 0.216 vs 0.449; CHI-X 0.299 vs 0.318). The A12 design diagnostic and the fits quantify the over-fill per stock and family.
- This speaks directly to the large literature that trains and evaluates execution agents only in simulators.

**G3. Fill calibration works as a calibration but not as a fix.**
- Fitting one fill-probability parameter per stock and family to the replay brings the simulator's L1 fill to the replay target. Nasdaq-40 training days went from 0.40 to 0.26 against a target of 0.26. Q1 is met on 2 of 3 datasets.
- On the main study the calibration is accurate on the training days but not on the 2025 test period (Q1 ratio 3.5), so Q1 is met on 2 of 4 datasets overall.
- Policies retrained on the calibrated simulators still do not beat AC on replay (Q4 not met on all 4). Rank agreement improves on 2 of 4 datasets but drops on Nasdaq-40 and on the main study, where it is negative (−0.62 before, −0.74 after; Q5).
- **Defensible statement:** "fill realism is necessary but not sufficient; the remaining gap is elsewhere (queue dynamics, price response, adverse selection)." That points to a clear next step.

**G4. Train where you trade.**
- A11 P5 is met everywhere: BRACE trained inside a dataset beats the Nasdaq-trained BRACE there on 4, 4 and 3 of 4 primary sets.
- This is a modest but clean replication result.

**G5. Methodology and scale (a legitimate contribution in itself).**
- **Pre-registration with dated amendments:** every post-hoc analysis is labelled exploratory, with predictions fixed before running.
- **A replay engine with exactness checks:** 0 state mismatches, and costs reproduced to 1e-5 hs.
- **Fill diagnostics:** they reproduce the stored costs exactly.
- **Scale:**
  - 64 methods (schedules, deep RL, evolution, hybrids, robust RL, ensembles, BRACE and its ablations) with their original settings and no per-dataset tuning;
  - 8 simulator families;
  - 4 datasets (Nasdaq main, Nasdaq-40, IEX, CHI-X);
  - recorded-flow replay under two fill rules;
  - standard benchmarks (Nevmyvaka–Feng–Kearns grid, LOBSTER 2012).
- **A hardware reproducibility check:** A12 cluster vs DGX copies, if the DGX copies arrive.

---

## 4. Bad results: report them plainly; do not spin

**B1. Registered hypotheses:** H_DR, H8 and R2 are not supported; R1 is not replicated in the simulator.
- Put them first in the results, exactly as registered. The paper's credibility rests on this.

**B2. BRACE is not a better execution policy on real data.**
- Average rank 44 of 63 on replay.
- Costlier than PPO on its own simulator on 9 of 11 replay sets.
- Never cheaper than AC on the replay sets (A12 Q4 fails on all three datasets).
- Rank 60–61 on IEX, CHI-X and crypto simulators.

**B3. The perturbation advantage of the main study does not replicate.**
- In the main study (A10), BRACE is cheaper than `stack@qrr` on 6 of 6 perturbation sets.
- A11 P1 is 0 of 6 on all three datasets.

**B4. CHI-X is the outlier everywhere.**
- Simulator and replay rank methods in roughly *opposite* order: Spearman −0.61 before calibration, −0.49 after.
- P2, P3, Q1 and Q6 all fail there.
- Treat CHI-X as evidence that the simulators do not describe that venue well (2020 data, 21 stocks, 22 days). Do not hide it.

**B5. Effect sizes vs retraining noise.**
- Retraining on other hardware is measured directly (23 Nov): median per-policy difference 0.003–0.046 hs, no systematic shift; BRACE moves by about 0.02–0.06 hs.
- The A12 BRACE differences (Nasdaq-40 +0.10 hs, IEX −0.11 to −0.15 hs) are above this floor but small.
- Any claim about calibration changing a *policy's* cost must clear this noise floor.

**B6. Everything after the core results is exploratory.**
- A9–A12 were written after results had been seen (each amendment states this).
- They can support findings and hypotheses for future work, not confirmatory claims.

---

## 5. How to steer the paper

> **Update (22 Nov):** the paper has an accepted abstract (BRACE.pdf). The framing to use is the abstract-aligned
> plan in `docs/PAPER_ABSTRACT_ALIGNMENT.md`: same evidence, organised around the abstract's three contributions and
> three evaluation axes. The alternative title below is kept only as a fallback.

### 5.1 Recommended framing (strongest and defensible)

**Working title:** *Robust, but not cheaper: a pre-registered multi-venue stress test of simulation-trained order
execution* (or: *What simulators get wrong about passive execution*).

**One-sentence pitch:** across 64 execution methods, 4 order-book datasets and replayed real order flow, adversarial
(BRACE) training reliably lowers simulated tail cost but not real cost, because LOB simulators systematically
over-fill resting orders and so mis-rank passive strategies; fixing the fill rate alone does not restore the ranking.

**Contributions, in this order:**
1. **Evaluation methodology:**
   - a recorded-flow replay with exactness checks and two fill rules;
   - fill diagnostics that reproduce stored costs;
   - a pre-registered protocol with dated exploratory amendments;
   - a 64-method, 4-dataset benchmark (release code and tables).
2. **Robust-RL finding:** the adversary is tail insurance. Use the isolated A10 control (`stack@qrr`) as the core evidence, with the A11 and A12 replications and the replay boundary.
3. **Sim-to-real finding:**
   - simulators flatter passive execution (the ranking reversal, fill-rate gaps);
   - fill calibration fixes the fill rate but not the ranking.
4. **Honest negatives:** the registered hypotheses, BRACE vs AC on replay, the CHI-X outlier. Present them as part of findings 2 and 3, not in an appendix.

**Why this is strong:** reviewers in ML for finance repeatedly ask whether sim-trained agents survive real data. Here
the question is answered with a pre-registered design, a strong classical baseline, isolation controls, and four
venues. The answer is "partly, and here is exactly where it breaks". That is publishable and citable; "BRACE beats
PPO" is not defensible on this evidence.

**Venues:** this framing suits an empirical, benchmark or "lessons" track, such as:
- ICAIF;
- the NeurIPS Datasets & Benchmarks track;
- TMLR;
- a quant-finance journal with an empirical-methods focus.

A pure methods track would reject a method that is not better on real data.

### 5.2 Alternative framing (narrower, riskier)

*BRACE as a tail-risk method* (risk-sensitive RL venue). Defensible only if scoped to simulated evaluation and stated
with the replay boundary (3 of 11). It is weaker because a reviewer will ask about real data immediately, and the
answer is unfavourable.

### 5.3 What not to claim

- That BRACE is cheaper than PPO or AC in general, or "transfers better" (R2 failed; replay rank 44).
- That fill calibration fixes sim-to-real.
- That the IEX A12 improvement is a general calibration effect: it plausibly comes from one recalibrated QR-R stock (eta 0.07).
- Anything from A9–A12 as confirmatory, or with p-values.
- Selective set choices. Always show the full block counts (below, above, contains 0).

### 5.4 Figures and tables that carry the story

1. **Risk–return plane:** mean cost vs CVaR95 for BRACE, `stack@qrr`, PPO and AC, simulator sets vs replay sets (one panel each). It shows G1 and its boundary at a glance.
2. **Ranking reversal:** each method's simulator rank vs its replay rank. The diagonal means agreement; label TWAP with limit orders, AC, PPO and BRACE. Include the per-dataset Spearman values (A12 Q5 row).
3. **Fill gap:** limit fill rate in the simulator vs replay per dataset, before and after calibration (P4, Q1, check_sim).
4. **The registered-hypothesis table,** unchanged, as the first results table.
5. **The A10 adversary-isolation block counts** (table 2.4 above).
6. **Replication matrix:** P1–P5 and Q1–Q6 across datasets, with main added when ready.

### 5.5 Limitations section (write it before a reviewer does)

- **The replay has no persistent price impact.** The policy's market orders do not change later recorded states. This favours aggressive orders and understates impact for large orders. Report the larger-order shift results next to it.
- **Two replay fill rules bracket queue position.** Registered: back of queue, with recorded cancellations ahead. Trade-through: fills only when the price trades through. Results are nearly identical between the two (rank agreement 0.77–1.00), which is reassuring.
- **Schedules have one deterministic "seed",** so their intervals come from the episodes, not from seeds.
- **Hardware (measured, 23 Nov).** Every A12 dataset was run twice, once trained on the DGX B200 and once on cluster GTX 1080 Ti / GP100. All 24 Q verdicts are identical. Across 684 independently retrained policies the per-policy cost difference has a median of 0.003-0.046 hs and no systematic direction (mean shift within ±0.024 hs); method rankings agree at 0.87-0.99. Hardware is not a confound.
- **CHI-X data are older and smaller** (2020, 22 days).
- **Multiple comparisons:** many sets and methods, so the text relies on block counts and interval locations, not single sets.

### 5.6 Optional work that would strengthen the paper most

1. **A small confirmatory test on genuinely new data,** registered now, before any of it is seen. For example, Nasdaq days after June 2026, or the 12 IEX days left unfetched, if access returns. Test only the two headline claims:
   - (i) BRACE − `stack@qrr` CVaR95 below 0 in simulation, and its sign on replay;
   - (ii) the simulator over-fills resting orders relative to replay.
   This turns the two exploratory findings into confirmatory ones, the biggest available upgrade.
2. **A noise-floor estimate:** retrain 2–3 policies (e.g. BRACE, `stack@qrr`) with the same seeds on two hardware types and report the spread. A12's two copies give this for free if the DGX results arrive.
3. **One mechanism probe for the residual gap after fill calibration.** For example, adverse selection: price move after a fill in the simulator vs replay. This points the "what simulators get wrong" message at a concrete fix.

---

## 6. Sources (all numbers above)

| Content | File |
|---|---|
| Registered hypotheses, main-study tables, BRACE position, rank summary | `results/v2/RESULTS.md`, `results/v2/numbers.json` |
| Replay checks and replay ranks (A9) | `results/v2/A9.md` |
| Adversary isolated, ablations, fills (A10) | `results/v2/A10.md`, `results/v2/tables/TB*.csv` |
| Per-dataset replication P1–P5 (A11) | `results/v2/A11.md`, `results/v2/numbers_a11.json` |
| A12 per dataset (copy of record) | `/wd/users/s24124/BRACE_A12/<ds>_cl/results/v2/a12_part.json` and `tables/A12_*.csv`; combined `BRACE_A12/A12.md` once main is done |
| Rules, amendments A1–A12 | `configs/v2_prereg.yaml` |
| Run log | `docs/PROGRESS.md` |
