# A14 amendment 1 (written 2026-11-28 ~12:10 IST, before any F3 output existed; hash in PLAN_A14_amend1.sha256)

Requested by the first author ("take that by 2 count"): two more independent draws of 4,096 windows on the same 107 fresh
days, `rp_fresh3` (seed 2915) and `rp_fresh4` (seed 2916), built and evaluated exactly as `rp_fresh2` (PLAN_A14.md F3):
`ppo_snes` s0-4 and `twap` with logging, then the cloneG and cloneA of each `ppo_snes` seed. Submitted as new jobs; the
running A14 jobs are not changed.

Change to F3's primary test H_A: the CVaR95 of policy and clone is computed over the pooled orders of every draw among
`rp_fresh`, `rp_fresh2`, `rp_fresh3`, `rp_fresh4` that is complete by 2026-11-28 23:59 IST (complete = all five
`ppo_snes` runs and their cloneG present); `rp_fresh` is always included. Test, statistic, alpha and bootstrap are
unchanged (days shared by all draws; seeds resampled).

Power (same approximation as PLAN_A14.md): with four draws (16,384 orders per run) the standard error of the seed-mean
difference is about 0.13 hs, and the power for the old-set effect of -0.31 hs is about 0.8.
