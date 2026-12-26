# A14 amendment 2: scenarios where Almgren-Chriss may fail (written 2026-11-28 ~12:35 IST, before any subgroup statistic
# was computed on any data; hash in PLAN_A14_amend2.sha256)

Asked by the first author: are there market scenarios, of practical importance, where classical AC is not good enough
and the BRACE policies beat it? Answered with a discovery / confirmation design so that a positive finding is credible.

## Scenarios (fixed now, chosen from AC's assumptions, not from results)
Every episode is labelled by the recorded market during its window. In the registered replay the market path does not
depend on the policy, so these labels are exogenous and the same for every policy. Within each replay set, episodes are
split into terciles (low / mid / high) of each feature:
- S-vol: realised volatility of the reference price during the episode, as the sum of squared changes in coarse ticks per
  minute. AC assumes constant volatility; high-volatility episodes are the stress case.
- S-trend: price change over the episode (end minus start, coarse ticks). AC assumes a martingale price; for a seller a
  falling price is the adverse case, where adaptive selling could matter.
- S-depth: visible bid depth (3 levels, AES units) at the episode start. AC assumes the impact is the same for every
  order; a thin book is the illiquid case.
- S-imb: best-level imbalance at the start, (bid - ask) / (bid + ask). AC ignores order-book signals.
- S-act: market activity, the number of recorded events during the episode per minute.
- S-size: order size relative to daily volume (`q_frac`).
- S-T: horizon, 3 versus 6 minutes (two groups, not terciles).

That gives 6 x 3 + 2 = 20 scenario groups.

## Discovery (the 11 old replay sets; stored episodes; exploratory)
- Policies: plain BRACE policy `stack` (10 seeds), BRACE + SNES `ppo_snes` (5), `brace` (5).
- Statistic: per scenario group, D against the AC-MO frontier (E1's 12 AC schedules, evaluated on the same episodes).
  Mean and CVaR95 are computed within the group per set, then averaged over the 11 sets. Two-way bootstrap over days and
  seeds, 2,000 resamples. One-sided p for D < 0, with Benjamini-Hochberg over the 60 tests (20 groups x 3 policies).
- Also reported, without bootstrap, for every group: the point estimates for all 64 stored methods, and the rank of each
  BRACE policy by mean, CVaR95 and D. This shows whether a BRACE policy beats the other learned methods and the
  schedules there.
- Carried forward to confirmation: every (group, policy) pair with BH q < 0.10 for D < 0. If none qualifies, the
  answer is "no scenario found", and the full table is reported either way.

## Confirmation (fresh days `rp_fresh`, E5 episodes; confirmatory for the carried-forward pairs)
- Same features and the same within-set tercile rule, applied to `rp_fresh` (4,096 episodes, 107 days), with the AC grid
  stored by E5.
- One-sided test of D < 0 per carried-forward pair; days and seeds bootstrap, 10,000 resamples; Holm across the pairs;
  alpha 0.05.
- The same pairs are also reported under the deeper book (F1, h = 0), against the 6 AC points evaluated there, to show
  whether a win depends on the replay's depth rule.

## Stress simulators (descriptive, new schedule evaluations)
- AC-MO grid (12) plus `twap` and `ac_cal` (gate: must reproduce the stored costs), evaluated on the stress and unseen
  simulator sets: e9_hivol, e9_horizon, e9_size, e5_knn, e5_abm, e5_gen.
- For all 64 methods' stored episodes there: D against the AC frontier and ranks.
- The study found that simulators order tail risk as real flow does (Spearman 0.77-0.96) but not mean cost, so these
  results are read for the tail, as stress evidence.

## Honesty rules
- Every group is reported, not only those where a BRACE policy wins.
- A group that wins in discovery but not in confirmation is reported as not confirmed.
- No new groups are added after results are seen; any later idea is labelled post hoc.
