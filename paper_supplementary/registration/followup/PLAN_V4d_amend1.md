# PLAN v4d, amendment 1

Written 21 Dec 2026 (06:35 IST), before any v4d main run was submitted and before any flat, thin or thick
result was read (six code-check runs on rp_u25 are still building their environment). PLAN_V4d_stress.md is unchanged.

## What was wrong

G-path assumes that a rule beyond the record changes prices only. That holds for the open-loop policies (TWAP and the
14 AC schedules): their child orders do not depend on what they observe. It need not hold for the ten TWAP + SNES
policies, whose observation includes the running cost (brace.sim.env.ExecEnv.obs: cost_hs / 10). A different price for
an order beyond the record can therefore change their later decisions. Their run under each rule is then the correct
evaluation (the policy acts on what it observes), and the pairing rests on the same orders and windows (asserted for
every run by brace.replay.pairing.same_draws when the results are loaded), not on equal paths.

## Changes

- **G-path** is required for TWAP and the 14 AC schedules under flat, thin and thick: their inventory paths equal those
  of the stored h = 0 runs up to float32 rounding (max absolute difference <= 1e-6 of the order; the stored runs come
  from other nodes, and v4b found costs to reproduce across nodes to 3e-5 hs, not bit for bit).
- For the ten overlays and their clones (rebuilt from each setting's own overlay paths, as planned) the share of
  orders whose path differs from h = 0 is reported, not gated.
- Nothing else changes: settings, draws, tests P1-P6, seed 20261222, the Holm family and the readings are as in
  PLAN_V4d_stress.md.
