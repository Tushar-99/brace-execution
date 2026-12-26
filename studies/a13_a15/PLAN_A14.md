# A14: short-run additions to the independent review (registered before any A14 job)

Written 2026-11-28 12:05 IST, before any A14 evaluation or analysis job was started. Hash in `PLAN_A14.sha256`.
Approval: the first author reported in the review session (2026-11-28, ~11:55 IST) that the co-authors approved the
improvement plan of which this is the short-run part. Co-author signatures are to be added here; until then this is a
registration approved by message, not a signed one.

What was already seen when this was written: all A13 results (PLAN.md, RESULTS.md), including E4 (deep book on the 11
old replay sets) and E2 (clones on the 11 old sets). Not seen: any deep-book or clone result on the fresh IEX days
(`rp_fresh`), and no frontier statistic for methods other than the three in E1.

Code: `review_A13/scripts` (harness, run_eval, a13stats, analyze) as used in A13, plus `analyze_a14.py`. Replay on cluster
CPUs (BRACE_DEVICE=cpu), the study's draws and warm-up, as in A13. Costs in hs (primary) and bps.

## F1 Does the confirmed tail result (C1) survive a deeper book on the fresh days? (sensitivity of a confirmed claim)
- Set: `rp_fresh` (E5 windows, 4,096 episodes, 107 IEX days 2026-06-15..11-13). Replay: the E4 model (harness
  `ImpactReplaySim`) at half-life h = 0 s (deeper book, no persistent depletion) and h = 60 s (as in E4).
- Policies: the 32 of E4 (`twap`, `ac_cal`, `a9_kl`, AC-MO kappaT 0.01/1/2/4/8/32, compressed TWAP 4/6/8, `stack` s0-9,
  `ppo_snes` s0-4, `brace` s0-4).
- Statistics: as E5 (days resampled, seeds resampled within method, 10,000). Contrasts per h: CVaR95(stack) - CVaR95(twap)
  and D of `stack` against the AC-MO points of that h; the same for BRACE + SNES and `brace`.
- Prediction (from E4 on the old sets): at h = 0 the plain policy's tail advantage over TWAP shrinks and its 95 % interval
  is not entirely below 0.
- Reading rule: "C1 holds under a deeper book" if the upper end of the interval of CVaR95(stack) - CVaR95(twap) is below 0
  at both h = 0 and h = 60; otherwise "C1 depends on the replay's depth rule" and must be stated conditionally.

## F3 Is there an adaptive tail gain on the fresh days? (confirmatory, one primary test)
- Clones as in E2: deterministic schedules along each run's own mean holdings path (G: per horizon; A: per stock and
  horizon), market orders, same windows, registered replay rule.
- Data: `rp_fresh` (logged E5 runs) and a second independent draw of 4,096 windows on the same 107 days, `rp_fresh2`
  (same builder `fresh_windows.py`, seed 2914 instead of 2913), on which `ppo_snes` s0-4 and `twap` are evaluated with
  logging and then the clones.
- **Primary (H_A):** CVaR95(BRACE + SNES) - CVaR95(its cloneG) < 0, seed means, both draws pooled (8,192 episodes per run;
  CVaR over the pooled orders), one-sided, bootstrap over the 107 days (shared by both draws) and seeds, 10,000, alpha
  0.05. Single primary test, no multiplicity correction.
- Fallback, fixed now: if `rp_fresh2` is not complete by 2026-11-28 23:59 IST, H_A is tested on `rp_fresh` alone.
- Power (approximate, stated before any result): per-run standard error of the policy-minus-clone CVaR95 on the 11 old sets
  about 0.14 hs (E2 day intervals); scaled by episode count to 8,192 episodes and averaged over 5 correlated seeds,
  about 0.18 hs. For the old-set effect of -0.31 hs, power is about 0.5 (about 0.3 on `rp_fresh` alone). A non-significant
  result is therefore weak evidence of no effect.
- Prediction: the point estimate is below 0 (the E2 direction); whether the test rejects is uncertain (power above).
- Secondary, descriptive (`rp_fresh` only): `stack` (10) and `brace` (5) minus their cloneG and cloneA; share of the
  tail reduction versus TWAP that the clone reproduces (prediction for `stack`: >= 70 %, as in E2); mean-cost differences.

## F4 Frontier audit of all 63 methods on the 11 old replay sets (exploratory, stored episodes, no new runs)
- Every method of the study (all seeds as stored), 11-set average mean and CVaR95, D against F_AC (E1's AC-MO grid) and
  F_S (all E1 schedules), two-way bootstrap (days within strata, seeds within method), 2,000 resamples; one-sided
  p-values for D < 0 and D > 0 with Benjamini-Hochberg over methods; hs and bps.
- Prediction: no method has D < 0 after BH against F_AC; most learned methods have D > 0.

## F5 Clean-ups (no results change)
- PDF item 10: docstrings of `data/lobster.py` and `data/itch.py` that say "training split" are corrected to what v2
  does (per-day `aes_d`, `w_d`); `policy/cvar.py` calls the dual update PI (k_d = 0). Committed to git.
- The DGX environment (`pip freeze`, torch 2.7.1+cu128) is saved in `provenance/`.

## F6 Theory note (no data)
A derivation, stated as such, that a likelihood/KL-bounded adversary on the price or event dynamics turns the expected
cost into a risk-sensitive one (Donsker-Varadhan duality), and that in the Almgren-Chriss model the robust schedule is an
AC schedule whose urgency rises with the adversary's budget. A numerical check in the discrete AC model (N = 10).

## Considered and left to the full version
- Calibrating the replay's resilience half-life from the data. Tried first on `rp_lob12` (script `resilience.py`,
  depth-refill measure): degenerate, because the 3 coarse levels re-centre when the price moves and the measured depth
  recovers within 50 ms with overshoot. A proper calibration needs the propagator deconvolution of Bouchaud et al.
  (2004), which is a multi-day task. F1 therefore uses E4's settings.
- Dose-response training (adversary strength x risk budget), 10-level recorded depth, crypto replay, order-size sweep,
  a frontier-targeted method: training or data building of more than a day.
