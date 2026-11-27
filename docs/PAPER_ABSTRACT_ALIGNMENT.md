# Writing the BRACE paper inside the accepted abstract

Companion to `docs/PAPER_POSITIONING.md` (full scorecard and sources). This file answers one question: how to present
the evidence faithfully **and** stay close to the accepted abstract (`BRACE.pdf`, Chaturvedi & Thakur), without
forcing BRACE to "win". Status: 22 Nov 2026; every verdict is final (main-study A12 added 18:57).

---

## 0. Final claims to showcase (22 Nov, all results final)

Each claim gives a paper-ready sentence, its evidence, and its status. Status is one of: pre-registered;
exploratory with a prediction fixed before running; or descriptive.

**Claim 1. The exploitation-detection protocol works, and at scale it finds a real exploit.**
- **Injected artifacts:** held-out AUROC 1.00 (overall 0.95 [0.85, 1.00]); 16 of 29 policies exploit. Replicated on
  57 held-out policies (AUROC 1.00). Pre-registered (H7).
- **Recorded-flow replay with exactness checks:** 0 state mismatches over 12 sets; costs reproduced to ≤ 1.2e-5 hs.
- **Natural exploit, passive fills:** simulators over-fill resting orders.
  - BRACE's limit fill rate is 0.45 in the simulator vs 0.22 on replay (Nasdaq-40).
  - The main study after fill calibration: 0.39 vs 0.11.
  - TWAP with limit orders is the cheapest of 63 methods in the simulator and 60th on replay.
- **On the primary dataset the simulator ranks the 64 methods roughly opposite to real flow** (Spearman −0.62;
  −0.74 after calibration).
- Status: exploratory with fixed predictions (A9–A12; P4, Q1, Q5).

**Claim 2. Adversarial training is tail insurance.**
- **Isolated:** the same policy, simulator, seeds and budget, with vs without the adversary. CVaR95 is lower on 35 of
  50 simulator sets and higher on 1: −17.5 hs on test, −33.4 on held-out stocks, −20.5 under high volatility, −22.8
  at the longer horizon.
- **Replicated:** A11 P2 on IEX (11 below, 0 above) and Nasdaq-40 (12 / 0). A12 Q6 after fill calibration on the
  main study (11 / 0), Nasdaq-40 (13 / 0) and IEX (12 / 1). The original study shows the same sign (12.36 vs 13.20
  bps).
- **Boundary:** on replayed real flow the tail gain is clear on 3 of 11 sets, and the mean cost is +0.5 to +1.0 hs
  higher on 9 of 11. CHI-X does not show the effect.
- Status: exploratory with fixed predictions (P2, Q6) and descriptive (A10).

**Claim 3. The QR-R simulator is realistic where it matters for impact.**
- **Impact:** the meta-order impact exponent δ = 0.68 [0.56, 0.94] lies inside the published band. Pre-registered
  (H1b supported).
- **Fit:** +3.54 log-likelihood per event over QR.
- **Fills:** one fill parameter per stock and family hits the replay target on the training days (main: QR
  0.37 → 0.21, QR-R 0.34 → 0.20, target 0.22). On the test period it holds on 2 of 4 datasets (Nasdaq-40 1.34,
  IEX 0.96), not across years for the main study (3.5×).

**Claim 4. The residual-over-prior policy is safe and strong in simulation.**
- **Non-inferior to the best expert:** 2.04 vs 2.15 hs, p < 1e-12. Removing the prior costs +0.21 hs
  [0.13, 0.33]. Pre-registered (H3 supported).
- **Beats calibrated Almgren–Chriss in the simulators** on 5 of 6 primary comparisons (test −1.10 hs [−1.20, −0.99]).
- **On replay, Almgren–Chriss is cheaper** (average replay rank 16 vs 24). Report it next to the simulator result:
  Claim 1 explains it.

**Claim 5. Transfer holds within a venue; train where you trade.**
- **Original study:** passes held-out assets, high volatility, horizon and order size; fails on crypto.
- **v2, BRACE vs the same policy on the same simulator without the adversary** (`stack@qrr`): high volatility
  −2.20 [−2.47, −1.91], larger order −2.45 [−3.58, −1.35]. Against the policy trained on plain QR ("PPO" in the v2
  reports, which differs in simulator *and* adversary), the gaps are −0.57 [−1.00, −0.17] and −1.23 [−2.32, −0.17].
- **v2, BRACE vs Almgren–Chriss on the shift sets:** −1.85, −1.52 and −1.35 hs (ranks 7, 10 and 30 of 63).
- **Local training wins:** a policy trained inside a venue beats the Nasdaq-trained one on 4, 4 and 3 of 4 primary
  sets (A11 P5).
- **Scope:** within a venue only. Transfer fails across venues and simulator families.

**Claim 6 (an insight from a negative result). A likelihood constraint alone does not bound an execution adversary.**
- 0 of 14 configurations (0 of 18 in the follow-up) are both harmful and plausible.
- Likelihood-only harm is 6.49 hs, flat for ε × 0.5 to × 4.
- Knowledge constraints restore plausibility but leave almost no harm (0.38 hs).
- Status: pre-registered (C1 not supported). Present it as a finding about robust-RL design.

**Claim 7. Scale and rigour:**
- pre-registration with dated amendments;
- 64 methods with their published settings and no per-dataset tuning;
- 4 order-book datasets;
- 8 simulator families;
- replay under two fill rules;
- standard benchmarks;
- fill diagnostics that reproduce stored costs (535 of 540 exactly, 5 at float rounding);
- a hardware replication: every A12 dataset trained twice (DGX B200 vs cluster GPUs). All 24 verdicts are identical,
  and the per-policy cost difference has a median of 0.003-0.046 hs with no systematic shift.

**Must accompany the claims (same section, not an appendix):**
- registered v2 hypotheses H_DR, H8 and R2 not supported, R1 reversed in the simulator;
- BRACE not cheaper on real flow (replay rank 44 of 63; A12 Q4 0 of 4);
- belief: no post-switch gain;
- κ budget met on 77 % of levels;
- held-out transfer regret higher for BRACE (0.56 hs vs 0.28 for the same policy trained on plain QR);
- CHI-X as the outlier.

---

## 1. The key observation: the abstract promises components and an evaluation, not a win

Read the abstract's commitments literally.

- **It contributes three things** (last sentence):
  1. a likelihood-constrained adversarial market simulator;
  2. a Bayes-adaptive residual execution policy under explicit risk constraints;
  3. a protocol for detecting whether a learned execution policy has exploited its simulator.
- **It evaluates three things:**
  - (a) simulator realism against empirical meta-order impact;
  - (b) cross-simulator robustness through the transfer regret Δ(M→M′) between QR, generative and hybrid markets;
  - (c) transfer to held-out assets, horizons, order sizes and regimes.
- **It never states that BRACE is cheaper than baselines.** Its motivation is that policies exploit simulator artifacts, and that is exactly what the evidence shows most strongly.

So the honest paper and the accepted abstract are the **same paper**. Build the paper around the three components and the three evaluation axes. Report each verdict as found. Use contribution 3, the exploitation-detection protocol, as the lens that ties the results together.

---

## 2. Name the parts the way the abstract does

The v2 reports use code names that hide the mapping. In the paper:

| Abstract term | Code / report name | Note |
|---|---|---|
| QR core λ_QR | family `qr` | calibrated queue-reactive simulator |
| QR core corrected by b·tanh g (hybrid market) | family `qrr` ("QR-R") | the BRACE simulator, nominal (g fitted, not adversarial) |
| g optimised adversarially within G_ε | `brace` (= adversary "revised": likelihood + knowledge constraints); `brace_lik` (likelihood only = "as written"); `brace_know`; `brace_mean` | |
| The policy π_θ: prior ℓ₀ + bounded residual b_π·tanh Δ_θ, belief β_t, privileged critic, κ-conditioned CVaR Lagrangian | **`stack`**, called **"PPO" in the v2 reports** | Rename in the paper to *BRACE policy (no adversary)*. It **is** the abstract's policy, trained by PPO. |
| The full BRACE (policy trained against the adversarial simulator) | `brace` | |
| The same policy on the QR-R simulator without the adversary | `stack@qrr` (A10 control) | isolates the adversary exactly |
| Frozen prior (behaviour cloning of TWAP, VWAP, AC, placement experts) | `prior.pt`; ablation "from scratch" | |
| Exploitation-detection protocol | E6 / FU3 (train–test gap, prior divergence) + v2 replay checks (A9–A12) | |
| Transfer regret Δ(M→M′) | E5 / FU5 (held-out families KNN, agent-based, generative); v2 R2 sets e5_* | |

This renaming is accurate, not cosmetic. Without it a reader sees "PPO beats AC in the simulator" and "BRACE is worse
than PPO" and misses that both are results about the abstract's own components.

---

## 3. Every abstract claim, its evidence, and how to write it

Evidence comes from three studies:
- **Original:** BRACE 2012 LOBSTER day, `BRACE/REPORT.md`, pre-registered.
- **v2:** 16 Nasdaq stocks, 20 days, pre-registered H_DR, H8, R1, R2.
- **A9–A12:** exploratory amendments, written before running but after earlier results had been seen.

### 3.1 Contribution 1: the simulator

| Abstract says | Evidence | Status | Write it as |
|---|---|---|---|
| QR simulators are interpretable but omit trade→flow feedback; QR-R corrects the intensities with a bounded learned residual | Original H1a: QR-R +3.54 log-likelihood/event over QR (all intervals > 0), but −1.23 vs MDQR (tolerance −0.1) | partly | "The residual improves the QR core's fit substantially; a richer deep QR model fits better still." |
| Realism against empirical meta-order impact | Original H1b: QR-R impact exponent δ = 0.68 [0.56, 0.94], inside the published band | **supported** | Headline realism result. |
| (realism, broader) | v2: every family is distinguishable from real books (discriminator AUC 1.00; KNN 0.92). Fill realism: simulated limit fills exceed replay fills (A11 P4: Nasdaq-40 0.449 vs 0.216). A12 one-parameter fill calibration brings L1 fills to the replay target on the training days everywhere, and on the test period on 2 of 4 datasets (Q1; main study 3.5× over-fill in 2025). | finding | "Impact is realistic; passive fills are not. One fill parameter per stock and family fixes them where it was fitted, but not reliably across years." |
| g optimised adversarially within G_ε, giving counterparties "hostile yet consistent with observed order flow" | Original C1 / FU4: 0 of 14 (then 0 of 18) adversary configurations are both harmful and plausible. The likelihood-only adversary does 6.49 hs of harm, unchanged for ε × 0.5 to × 4, so the likelihood budget never binds. Knowledge constraints make it plausible but harmless. | **not achieved at this scale**: a substantive finding | "A likelihood ball alone does not constrain an execution adversary: harm is flat in ε. Plausibility needs knowledge constraints, and then the adversary is nearly harmless. 'Hostile yet consistent' is the right target, but likelihood is the wrong ruler." This finding matters for robust-MDP work in finance. Present it as a result, not a failure. |
| (what the adversary does to the policy) | v2 A10, exact isolation (`brace` vs `stack@qrr`: same policy, simulator, seeds, budget): CVaR95 lower on 35 of 50 simulator sets, higher on 1. Size: −17 hs test, −33 held-out, −20 high volatility. Replicated in A11 P2 (IEX, Nasdaq-40) and A12 Q6 (calibrated main study 11 of 13, Nasdaq-40 13 of 13, IEX 12 of 13). Not on CHI-X. On replay the tail gain holds on 3 of 11 sets and the mean cost rises (+0.5 to +1.0 hs on 9 of 11). Original E4 shows the same sign: BRACE revised CVaR95 12.36 bps vs 13.20 for the policy on nominal QR-R, at no significant mean cost. | **consistent in simulation; limited on real flow** | "Adversarial training acts as tail insurance: it lowers simulated CVaR95 reliably, across studies and datasets, at a mean-cost price that shows up on replayed real flow." This connects directly to the abstract's CVaR objective. |

### 3.2 Contribution 2: the policy

| Abstract says | Evidence | Status | Write it as |
|---|---|---|---|
| Bounded residual on the logits of a frozen behaviour prior | Original H3: residual (b = 2) 2.04 hs vs best expert 2.15 hs, non-inferior (p < 10⁻¹², episode level). Removing the prior costs +0.21 hs [0.13, 0.33] (2 seeds per ablation, not significant after Holm). | **supported** (learning speed weak) | "The residual design is safe: never worse than the best expert, and better than learning from scratch." |
| The policy (stack) vs classical execution | v2 R1: in the calibrated simulators the BRACE policy beats calibrated AC on 5 of 6 primary comparisons (AC − policy test +1.10 [+0.99, +1.20]). On replayed real order flow AC is cheaper on all three Nasdaq primary sets (3.44 vs 3.80, 2.58 vs 3.12, 3.67 vs 4.16); A9 average replay rank AC 16, policy 24. | **wins in simulation, not on replay** | Present the two side by side. That simulation and replay disagree is the protocol's main finding (3.3), not something to hide. |
| Belief β_t tracks regime switches | Original H4: post-switch difference −0.001 hs (p = 0.96). FU1 log-score criterion not met after an exact-filter bug fix. | not supported | "The belief encoder does not improve post-switch cost at this scale." Keep it in the method; report the null. |
| κ as input; sampling κ lets a single policy span the cost–risk frontier; CVaR_α ≤ κ enforced by a Lagrangian | Original H5: budget met on 77 % of the κ grid (target 90 %; FU6 also 77 % with 3 × longer training). v2: 0 % of the e8 grid for every one of the 48 methods evaluated on it, including BRACE and budget-aware AC (strict rule: the upper 97.5 % bootstrap bound of CVaR95 ≤ κ at each level). Reward shaping instead of the Lagrangian: +0.16 hs [0.08, 0.28] (not Holm-significant). | **partly**: the frontier is spanned, compliance is not reliable | "One κ-conditioned policy traces the cost–risk frontier, but budget compliance is approximate (77 % of budgets); no method, including classical risk-aware schedules, meets the strict grid." |
| Privileged critic | no isolated test | design only | Describe it; do not claim an effect. |

### 3.3 Contribution 3: the exploitation-detection protocol (the strongest part)

| Abstract says | Evidence | Status | Write it as |
|---|---|---|---|
| Policies exploit simulator artifacts; a protocol detects it | Original E6: train–test gap flags every exploiting policy on held-out injected artifacts. AUROC 1.00 held-out (0.95 [0.85, 1.00] overall); 16 of 29 policies exploit. FU3 replicates on independent episodes with 57 held-out policies (AUROC 1.00; sensitivity 0.67 at the tuned threshold). Transfer regret alone fails as a signal (AUROC 0.27). | **supported, replicated** | Lead result. Caveat: label and signal share the training-cost term, so part of the separation is structural. |
| (extension at scale: natural, not injected, exploitation) | v2 + A9: a replay of the recorded order flow, checked exactly (0 state mismatches; costs reproduced to ≤1.2e-5 hs). It reveals a real artifact: simulators over-fill resting limit orders. TWAP with limit orders is cheapest of 63 in the simulator (6.94 hs) and 60th of 63 on replay. Fill rates fall on replay (A11 P4). The simulator–replay rank agreement over 64 methods ranges from 0.80 down to −0.62 by venue; on the main dataset it is −0.62, i.e. roughly reversed (A12 Q5). A12 fill calibration fixes the fill rate but not the ranking. | **finding** | "Applied at scale with a replay of recorded flow, the protocol finds a natural exploitation channel that no injected artifact covered: optimistic passive fills. It ranks methods differently from the simulator, and fixing the fill rate alone does not restore the ranking." |

### 3.4 The three evaluation axes of the abstract

| Axis | Evidence | Status |
|---|---|---|
| (a) Realism vs meta-order impact | 3.1 above (H1b supported; fills not realistic until calibrated) | supported, with the fill caveat |
| (b) Cross-simulator robustness, transfer regret Δ(M→M′) between QR, generative and hybrid | Original C3/H2: BRACE revised ranks 50 of 66 on held-out regret. FU5: regret stack@qr 0.28, ensemble 0.43, stack 0.44, BRACE 0.56 hs (BRACE significantly worse than 3 of 4). v2 R2: BRACE − policy on the unseen KNN, agent-based and generative simulators and held-out stocks is inconclusive on all 4, point estimates +0.08 to +0.53. "Simple policies transfer best." | **not supported**. Report the regret table as promised; the pattern (regret grows with policy capacity) is itself the abstract's motivating claim about exploitation. |
| (c) Transfer to held-out assets, horizons, order sizes, regimes | Original H6: passes assets, high volatility, horizon and size; fails crypto. v2, BRACE vs the same policy on the same simulator without the adversary (stack@qrr): high volatility −2.20 [−2.47, −1.91], larger order −2.45 [−3.58, −1.35], longer horizon −0.16 [−0.60, +0.34]; vs the policy trained on plain QR ("PPO"): −0.57 [−1.00, −0.17], −1.23 [−2.32, −0.17], −0.45 [−0.88, +0.02], held-out stocks +0.53 (inconclusive). BRACE vs AC: −1.85 / −1.35 / −1.52 hs. Across venues it fails: BRACE ranks 60–61 of 63 on IEX, CHI-X and crypto. A11 P5: training inside a venue beats the Nasdaq-trained policy on 4, 4 and 3 of 4 primary sets. | **supported within a venue** (horizon, size, volatility regime, stocks); **not across venues** |

---

## 4. Paper structure that mirrors the abstract

1. **Introduction:** the abstract's motivation, unchanged. Close the introduction with the five findings in section 5 below.
2. **Method:**
   - 2.1 the QR-R simulator and the adversary within G_ε (both constraint variants);
   - 2.2 the policy (prior, residual, belief, privileged critic, κ-conditioned CVaR Lagrangian);
   - 2.3 the exploitation-detection protocol (train–test gap, prior divergence, and the recorded-flow replay with its exactness checks and two fill rules).
3. **Experimental design:**
   - pre-registration;
   - datasets: LOBSTER 2012 (component study); Nasdaq 2019–2026 (16 stocks, 20 days); per-venue replications IEX, CHI-X and Nasdaq-40;
   - 64 methods with their published settings and no per-dataset tuning;
   - statistics (seed bootstrap, Holm).
   - State plainly which analyses are confirmatory and which are exploratory.
4. **Results, ordered as the abstract's evaluation:**
   - 4.1 simulator realism: impact (H1b), fit (H1a), fills (A10–A12);
   - 4.2 the adversary: gate result (C1) and its effect on the policy (A10 tail insurance; replications);
   - 4.3 the policy: residual (H3), belief (H4), κ frontier (H5 / e8);
   - 4.4 cross-simulator transfer regret (E5 / FU5 / R2);
   - 4.5 held-out assets, horizons, sizes, regimes, venues (H6, v2 shifts and markets, A11);
   - 4.6 exploitation detection: injected (E6 / FU3), then natural, via replay (A9, A12).
   - Put the registered verdict table (original nine claims plus v2 H_DR, H8, R1, R2) at the start of section 4, unedited.
5. **Discussion:**
   - what the components buy: tail insurance, safe residual, a protocol that finds real exploitation;
   - what they don't: a binding likelihood adversary, a useful belief, cross-venue transfer, lower real cost;
   - and why: optimistic passive fills.
6. **Limitations:**
   - scale of the component study;
   - the replay has no persistent impact;
   - schedules have one seed;
   - mixed hardware: measured by retraining every A12 dataset on both DGX and cluster GPUs; no systematic effect (median 0.003–0.046 hs per policy), all verdicts identical;
   - exploratory status of A9–A12.

---

## 5. Five findings to state in the introduction and conclusion

Each finding is accurate, matches the abstract's structure, and claims no win:

1. **The exploitation-detection protocol works,** on injected artifacts (held-out AUROC 1.00, replicated) and at scale on recorded order flow. There it uncovers a natural artifact: simulators over-fill resting limit orders, which flatters passive strategies and reorders methods.
2. **The QR-R simulator reproduces empirical meta-order impact** and fits order flow far better than QR. Its passive fills are optimistic. One fill parameter per stock and family brings them to the replay level on the training days, and on the test period of 2 of 4 datasets. On the main study's 2025 test period the simulator still over-fills 3.5×, so the calibration does not carry across years.
3. **A likelihood constraint alone does not make an adversary plausible.** Harm is insensitive to ε, and the plausible adversaries are nearly harmless. Training against it still acts as tail insurance: lower simulated CVaR95 across studies and venues, at a mean-cost price on real flow.
4. **The residual-over-prior policy is safe and strong in simulation.** It is never worse than the best expert and beats calibrated Almgren–Chriss in the simulators. On replayed real flow, simple schedules (TWAP, VWAP, AC) remain cheapest, as the protocol predicts once fills are taken into account.
5. **Transfer holds within a venue** (assets, horizons, order sizes, volatility regimes) but not across simulator families or venues. Transfer regret grows with policy capacity, the exploitation risk that motivated BRACE.

---

## 6. Handling the abstract's strongest phrases in the body

Keep the abstract text as accepted. In the body, state each design goal as a goal and its outcome as found:

| Abstract phrase | Body treatment |
|---|---|
| "counterparties that are hostile yet consistent with observed order flow" | Present as the design target. Section 4.2 reports that no configuration meets both, and why (the likelihood budget never binds). |
| "the agent acts on a belief over latent liquidity … tracks regime switches" | Describe the encoder; section 4.3 reports the null post-switch effect. |
| "sampling κ lets a single policy span the cost–risk frontier" | Show the frontier figure (cost vs CVaR over κ); report compliance at 77 % of budgets. |
| "cross-simulator robustness through the transfer regret" | Give the full regret table, including that simple policies have the lowest regret. |

If the venue allows a light camera-ready edit, one added closing sentence keeps the abstract faithful to the results
without changing anything accepted:

> *"Evaluated across four order-book datasets and a replay of recorded order flow, the detection protocol reveals that
> simulators over-fill passive orders; adversarial training lowers simulated tail cost but not real execution cost, and
> simple schedules remain hard to beat on real flow."*

Only use it if the edit policy allows it. The paper does not need it.

---

## 7. Gaps between the abstract and the evidence, and how to close them with existing data

| Gap | Closing it (no new training) |
|---|---|
| Transfer regret Δ(M→M′) at v2 scale | Original E5 / FU5 give the promised table. In v2, add a cross-venue regret table from A11, where Nasdaq-trained minus locally trained costs on each venue are exactly Δ(Nasdaq→venue). Add sim→replay regret per method from A9 (replay minus simulator, already computed). |
| Meta-order impact realism at v2 scale | Only the original study tested it (E2). Say so, and cite the v2 realism distances as supporting evidence. |
| Belief and privileged critic effects | Original ablations only (2 seeds). Report them as limited evidence. |
| Main-study A12 | Done. Q6 met (tail insurance on the primary dataset after calibration). Q5: rank agreement −0.62 → −0.74, the simulator ranks methods roughly opposite to real flow. Q1: calibration accurate on the training days, 3.5× over-fill on the 2025 test period. |

Optional, if time allows before submission: register now, and run on genuinely unseen days, one confirmatory test of
findings 1 and 3. Test that BRACE − (policy without adversary) CVaR95 < 0 in simulation, and that the simulator's
limit fill rate exceeds the replay's. This moves the two most important exploratory findings into the confirmatory
column.

---

## 8. Sources

- Original study verdicts and numbers: `/wd/users/s24124/BRACE/REPORT.md`, `results/REPORT_numbers.md`, `results/followup/summary.json`.
- v2 and amendments: `results/v2/RESULTS.md`, `A9.md`, `A10.md`, `A11.md`; `BRACE_A12/<ds>_cl/results/v2/a12_part.json`; rules in `configs/v2_prereg.yaml`.
- Full scorecard: `docs/PAPER_POSITIONING.md`.
