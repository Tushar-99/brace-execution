# BRACE — results

Results of the full experimental plan (E0–E15) of *"BRACE — Literature Review, Alternatives Analysis
& Experimental Design"*, run to completion on 2026-11-11. All numbers come from
[`results/REPORT_numbers.md`](results/REPORT_numbers.md) (every table in full) and
[`results/claims_evidence.csv`](results/claims_evidence.csv). How the run was executed and what
changed along the way is in [`AUDIT.md`](AUDIT.md); deviations from the PDF's design (data, scale,
simulator substitutes) are in [`docs/deviations.md`](docs/deviations.md). The publication set of
figures and tables, with independently verified numbers, is in [`research_paper/`](research_paper/README.md).

Units: **hs** = implementation shortfall in half-spreads (lower is better); **bps** = basis points.
Thresholds were pre-registered in `configs/prereg.yaml` before any test-split evaluation.

## Verdict

| Claim / hypothesis | Experiment | Result | Verdict |
|---|---|---|---|
| H1a QR-R fits held-out flow better than QR and within tolerance of MDQR | E1 | +3.54 LL/event over QR (all CIs > 0), but −1.23 vs MDQR (tolerance −0.1) | Not supported |
| H1b QR-R meta-order impact inside the published band | E2 | δ = 0.68, CI [0.56, 0.94] | **Supported** |
| C1 Constrained adversary is harmful yet plausible (go/no-go gate) | E3 | 0 of 14 configurations pass | Not supported → ensemble becomes the main method |
| C3/H2 Constrained-adversary training lowers held-out transfer regret | E5, E4 | BRACE revised ranks 50 of 66 on held-out regret | Not supported |
| C2/H7 Exploitation is detectable (AUROC ≥ 0.80 on held-out artifacts) | E6 | Train–test gap signal: AUROC 1.00 held-out (0.95 overall), 16 of 29 policies exploiting | **Supported** |
| H3 Residual over the behaviour prior is sample-efficient and non-inferior to the best expert | E10 | Residual b = 2: 2.04 hs vs best expert 2.15 hs on the test set, non-inferiority p < 10⁻¹² (episode-level test); target reached by 1 of 3 seeds vs 0 of 3 from scratch | **Supported** (weak on learning speed) |
| H4 Switching belief beats memory after regime switches | E7 | Post-switch difference −0.001 hs (Welch p = 0.96) | Not supported |
| H5 One κ-conditioned policy keeps CVaR ≤ κ on ≥ 90 % of the grid | E8 | 77 % of the grid | Not supported |
| H6 Regret below threshold on every held-out axis | E9 | Passes assets, high volatility, horizon, size; fails crypto | Not supported |

Three of nine pass. The core idea, adversarial training against a likelihood- and
knowledge-constrained simulator, is **not supported at this scale**. The exploitation-detection
protocol and the behaviour-prior residual both work as designed.

These verdicts are final. A follow-up study, specified afterwards (see [Follow-up study](#follow-up-study)), does not
change them; it weakens BRACE's one favourable result and strengthens the negative ones.

## Key findings

**1. The likelihood constraint alone does not stop an adversary (E3).** This is the central
critique in the PDF, and the run confirms it. The likelihood-only adversary does 6.49 hs of harm
[6.25, 6.73] and stays inside its likelihood budget for ε ≥ 1×, but none of its probe impacts lands in
the published band. Harm is the same for ε × 0.5 to ε × 4, so the budget never binds. Adding the
knowledge constraints cuts harm to 0.38 hs [0.24, 0.53], but those configurations fail the
stylised-fact check (+27 % distance, limit 10 %) or, at small ε, the likelihood check. The only
configuration that passes every plausibility check (revised, ε × 0.5) does no harm (−0.01 hs).
No configuration is "hostile yet consistent", so under the PDF's Phase-4 rule the ensembles (A3/A4)
become the main robustness method.

**2. In-distribution cost (E4, test-period nominal QR-R).** Most methods lie between 1.8 and 2.25 hs. After Holm correction, only the stack trained in the QR family beats BRACE revised.

| Method | mean hs [95 % CI] | mean bps | CVaR95 bps | Δ vs BRACE revised (Holm p) |
|---|---|---|---|---|
| Stack trained in QR | 1.604 [1.531, 1.654] | 2.95 | 16.12 | −0.535 (0.016) |
| Cross-family ensemble (A4) | 1.993 [1.746, 2.134] | 3.45 | 13.80 | −0.145 (1.0) |
| BRACE stack, nominal QR-R | 2.036 [1.917, 2.121] | 3.50 | 13.20 | −0.103 (1.0) |
| TWAP | 2.113 | 3.61 | 13.15 | −0.026 |
| Posterior ensemble (A3) | 2.120 [2.072, 2.146] | 3.61 | 13.23 | −0.018 (1.0) |
| **BRACE revised** | 2.138 [2.070, 2.190] | 3.64 | **12.36** | — |
| Best expert | 2.149 | 3.66 | 11.50 | +0.010 |
| Almgren–Chriss (calibrated) | 2.152 | 3.67 | 11.86 | +0.014 |
| Param. schedule CMA-ES (A11) | 2.154 [2.043, 2.221] | 3.66 | 13.50 | +0.016 (1.0) |
| BRACE as written (likelihood-only) | 2.162 [2.148, 2.179] | 3.67 | 12.14 | +0.023 (1.0) |

BRACE revised's CVaR95 (12.36 bps) is lower than that of A3, A4, A11 and most stack variants
(13–16 bps), at no significant mean cost. The recurrent-PPO baselines (12.15–12.22 bps) and the
analytic schedules (best expert 11.50, A9 11.55) are lower still.

**3. Simple policies transfer best (E5, held-out KNN / agent-based / generative families).**
Lowest held-out regret: A11 trained in KNN (one of the held-out families) 0.201 hs, A11 with deterministic-flow artifact 0.254, stack
in QR 0.283 [0.236, 0.338], logistic-normal AC 0.338. A4 scores 0.453, the nominal BRACE stack 0.472,
and BRACE revised 0.572 [0.518, 0.600]. After Holm correction, no method differs significantly from
BRACE revised. This matches the PDF's hypothesis that exploitation risk grows with policy capacity.

**4. Exploitation is detectable (E6).** On the five injected artifact sets, the gap between training
and test simulator performance flags every exploiting policy: held-out AUROC 1.00, sensitivity 1.00,
specificity 1.00 at threshold 0.875; overall AUROC 0.95 [0.85, 1.00]. Prior divergence comes second
(held-out AUROC 0.88). Transfer regret alone fails as a signal (held-out AUROC 0.27). The gap and the
ground-truth label both subtract the training-simulator cost, so part of the perfect separation is
structural, and the held-out set has only 14 policies.

**5. Training against an adversary buys robustness to post-hoc attack (E13).** A fresh unconstrained
adversary trained against each frozen policy adds 13.8 hs to A11, 22.8 hs to the nominal stack and
23.8 hs to A4, but nothing to BRACE revised (−0.36 hs). Against the constrained ("revised") post-hoc
adversary, BRACE gains +0.51 hs and A4 still +18.6 hs. Most of the unconstrained attack is
off-manifold, so this shows robustness only against this attack class.

**6. The behaviour prior helps (E10, E11).** Removing the prior (training from scratch) costs
+0.21 hs [0.13, 0.33], and reward-shaped risk instead of the CVaR Lagrangian costs +0.16 hs
[0.08, 0.28]. No ablation survives Holm correction (the "component_justified" column is False for all
20), mainly because there are only 2 seeds per ablation.

**7. Belief and risk constraint (E7, E8).** The switching belief does not reduce post-switch cost
versus a policy without belief input (−0.001 hs, p = 0.96). Its log-score is 1.32 nats/decision
*above* the exact filter's, so the pre-registered log-score criterion is met. A belief beating the exact
filter while its Brier score is much worse (0.98 vs 0.34) points to a problem in the log-score
computation, so that comparison is not reliable. (Cause, found later: a numerical underflow in the exact filter; see
the follow-up study.) The κ-conditioned
policy meets its CVaR budget on 77 % of the κ grid (per seed 0.8 / 0.7 / 0.8), short of the 90 %
target.

## Follow-up study

Run on 2026-11-11 after the paper audit, under `configs/followup_prereg.yaml` (written before any follow-up run;
320 jobs, 0 failures). Results: `results/followup/summary.json`; paper version: Table 5 of
[`research_paper/`](research_paper/README.md), independently verified.

| Follow-up | Change | Result | Outcome |
|---|---|---|---|
| FU1 regime belief | Exact-filter underflow fixed (all-zero belief on 25 % of decisions, now 0 %); oracle-belief policy retrained | Log-score: exact filter −0.85, switching belief −2.38 nats/decision; gap 1.53 (criterion ≤ 0.15) | Criterion not met |
| FU2 post-hoc attack | 3 policy seeds × 3 attacker seeds (was 1 run) | Unconstrained: BRACE 11.26 hs [2.08, 26.87]; stack 22.24, ensemble 28.71, parametric 31.37, PPO-DR 0.95. Constrained: BRACE 2.24 hs; no Holm-adjusted difference significant | Table 4c advantage does not replicate |
| FU3 detection | Label and signals on independent episodes; 57 held-out policies incl. new flaw `queue_front` | Cost gap AUROC 1.00 [1.00, 1.00]; sensitivity 0.67, specificity 1.00 at the tuned threshold | Criterion met (shared training-cost term remains) |
| FU4 adversary gate | 3 adversary seeds; ε × 0.6–0.9 added (18 configurations, 54 runs) | 0 configurations pass; LL drop negative in 44 of 54 runs; budget exceeded only by the b = 8 adversary (3 runs) | Not supported |
| FU5 transfer | 10 seeds for 5 strategies | Regret: stack@qr 0.28, ensemble 0.43, stack 0.44, parametric 0.52, BRACE 0.56 hs; BRACE significantly worse than 3 of 4 | No advantage for BRACE |
| FU6 training length | 60 instead of 20 PPO iterations | BRACE cost +0.03 hs (p = 0.61); risk budget met on 77 % of the κ grid (target 90 %) | Criterion not met |

## Caveats

- **Scale.** 3 seeds (2 for ablations), 20 PPO iterations, 1024–2048 evaluation episodes, one
  LOBSTER sample day. Confidence intervals are wide and few pairwise differences are significant.
- **KNN held-out market is cap-bound.** About 19 % of KNN env-epochs hit the event cap and are
  truncated, so KNN regret partly reflects truncation.
- **CRN across GPU models is approximate** (GTX 1080 Ti vs Quadro GP100).
- **E12 Sobol first-order indices fall outside [0, 1]** with N = 8. Use the total-effect indices
  only qualitatively; θ multiplier dominates (S_T = 0.80).
- **E12 queue-position check is uninformative.** The policy rarely rests limit orders, so the
  `cancel never` and `cancel always` sets coincide.
- **E15 replay measures direct impact only** and is biased in favour of aggressive policies.
- **PPO-DR seeds nearly coincide.** The three `ppo_dr@qrr` seeds give identical costs in every episode in 7 of the 9
  E4/E5 evaluation sets (greedy policies nearly identical), so that method has about one effective seed.

All failure cases, with cause, evidence and residual risk, are in table T15
(`results/tables/T15_limitations.csv`).

## Compute

About 63 GPU-hours of measured training time; 36 of those hours went to the 91 BRACE-stack runs
(E14, `results/tables/T14b_training_time.csv`). Evaluation covered 1262 (set, policy) pairs. Per-family
simulator cost is in T14.

## Where the outputs are

| Path | Contents |
|---|---|
| `results/REPORT_numbers.md` | Every result table (E0–E15) as produced by the analysis code |
| `results/claims_evidence.csv` | Claim → experiment → metric → evidence → verdict → figure/table |
| `results/figures/`, `paper/figures/` | F1–F26 (PNG + PDF) |
| `results/tables/`, `paper/tables/` | T1–T17 (CSV + LaTeX) |
| `results/metrics/` | Per-experiment metric files |
| `results/episodes/<set>/<policy>.parquet` | Raw per-episode evaluation records |
| `results/runs/{train,calls}/` | Run registry (config hash, code version, hardware, timing) |
| `results/report_status.json` | Build status of every analysis, figure and table |

To rebuild every figure, table and number from the stored episodes:
`python scripts/make_report.py && python scripts/build_report_md.py`
