# PLAN_V3 amendment 3 (2026-12-02): W2a, a test-time worst-case adversary against every frozen policy

Written before any W2a run. Code: scripts/v3/adv_stress.py (branch v3, snapshot in provenance/). In the QR-R training
simulator, BRACE's own adversary (v2 "revised" variant: likelihood, impact and round-trip constraints) with budget
multiplier m in {1, 2, 4} is optimised against each frozen policy for 20 Adam steps (the policy is never updated);
each policy is then evaluated on 2,048 episodes at kappa = k_ref, perturbed and unperturbed, common random numbers.

Policies: TWAP; AC kT 1, 3, 6; MMM kT 3; BRACE (stack@qr) s0-9; BRACE + SNES s0-4; adversarial BRACE (brace@qrr)
s0-9 (s5-9 from W2b); its no-adversary twin (stack@qrr) s0-9; W6 BRACE s0-9.

- **T13 (robustness, the claim adversarial training makes)**: for each m, adversarial BRACE's worst-case CVaR95 is
  below its twin's: one-sided permutation test over the 10 + 10 seeds (difference of mean per-seed worst-case CVaR95,
  all 184,756 splits), Holm over m in {1, 2, 4}.
Reported beside it (descriptive): clean and worst-case mean and CVaR95 of every policy and the increase under attack.
