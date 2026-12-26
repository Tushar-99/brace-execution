# BRACE v3 phase 2, part 1: trainings on the DGX (plan, fixed before any phase-2 job)

Written 2026-12-02 after the user's go-ahead ("launch phase 2 on the DGX"); before any phase-2 training. Code: branch
`v3` (brace.v3.baselines, scripts/v3/train_v3.py). DGX roots ~/brace_dgx/v3/root_main (v2 prior) and root_w6 (W6
prior); both use the v2 kappa range (k_ref 18.58) and the v2 config and budgets. Evaluation is CPU replay on the cluster.

## Trainings

| Arm | Method / family / tag | Seeds | Purpose |
|---|---|---|---|
| W6 | stack / qr / w6, prior refit with v2 experts + AC kT 3, AC kT 6, MMM kT 3 | 0-9 | L6: can learned timing on a CVaR-optimal prior beat the schedule frontier |
| W2b | brace / qrr and stack / qrr (no adversary) | 5-9 each (0-4 exist) | L2: 10 v 10 seeds for a confirmatory adversary test |
| W2c | brace / qrr / eps0.5, eps2, eps4 (adversary budget multiplier) | 0-4 each | L2: dose-response (eps 0 = stack@qrr, 1 = brace@qrr) |

## Tests (day-clustered paired bootstrap, 10,000 resamples, seed 20261204, one-sided alpha 0.05)

- **T7 (W6, fresh days, registered replay)**: W6-BRACE (10 seeds) lies below the AC market-order frontier at its own
  CVaR95: risk-matched difference (W6 mean minus the interpolated AC-grid mean at W6's CVaR95, AC grid kT 0.01-32 of
  review_A13 out_k18/E5) has its 95 % interval entirely below 0 and one-sided p < 0.05.
- **T8 (W6, fresh days, real deep book h = 0)**: W6-BRACE CVaR95 below TWAP.
- **T9 / T10 (W2b, U25 at 15 minutes, selling / buying; new windows, seed 2981)**: adversarial BRACE (s0-s9) CVaR95
  below its twin (stack@qrr s0-s9). Holm over T9-T10.
- **T11 (W2c, fresh days, registered replay)**: CVaR95 decreases with the adversary budget: one-sided Spearman
  correlation between eps in {0, 0.5, 1, 2, 4} and per-seed CVaR95 below 0 (p < 0.05, permutation over seeds).

Holm families: {T7, T8}, {T9, T10}, {T11}. Levels reported side by side; failures as prominently as successes.
