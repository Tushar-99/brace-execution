# PLAN v6, amendment 7: one buy-side draw group made on AVX-only nodes; the scan's buy-side reference

Written 25 Dec 2026 17:49:46 IST, after PLAN_V6_benchmark.md (05e9e579) and amendments 1-6 (98bfe592, 9dfdd5bd, 06488050, b22f507f,
39c2b8b1, 508fc2d7), after the final fingerprint scan of amendment 6 (scan 3) and per-task scoring, before the reruns this
amendment orders and before the final UB_results.json.

## What is found

- Scan 3 (ub_draw_scan2.py after all runs; ub_fallback/results/draw_scan3_20261225.json): 11,809 runs, 3 differ by more than
  one float32 step from their draw's reference (all made on n108, job 198309, saved after scan 2); with one clone built
  from one of them, 4 runs were moved to ub_fallback/quarantine_avx_only/round2_20261225/ and made again on AVX2/AVX-512
  nodes (jobs 198719-198721) under amendment 6. Known host for 10,739 runs, no disagreement with the fingerprint.
- 13 buy-side draw groups have no reference in the scan. Amendment 6 described them as groups "with no logged host" that
  are consistent within one step. That was not accurate for one of them: the scan skips a group when none of its runs has
  a logged AVX2/AVX-512 host, which includes a group whose logged hosts are all AVX-only. Within each of the 13 groups the
  order sizes agree within one step (draw_scan3_noref_groups.json). The buy side uses the same orders as the sell side of
  the same draw. Against the sell-side reference of the same draw (a run on a known AVX2/AVX-512 host), 12 groups agree
  within one float32 step on every order (draw_scan3_buy_vs_sell.json). The 13th, NQ-HO40 buy rp_ho (35 runs, the stress
  setting "buying", core runs only), differs by up to 8 steps on 327 of 4,096 orders: the AVX-only fingerprint. Its pool
  logs (poolB lines 198-202, 22-23 Dec) put all five lines on n106, n108, n109 and n112 (AVX-only).
- None of the 35 runs enters B1-B10 or the primary leaderboard; they enter only the descriptive buy-side stress row of
  NQ-HO40.

## Change

- Amendment 6's rule applies to these 35 runs: they are not used. They are moved, not deleted, to
  ub_fallback/quarantine_avx_only/round3_20261225/ and made again on AVX2/AVX-512 nodes.
- The scan is corrected: a buy-side group whose runs have no logged AVX2/AVX-512 host takes as its reference the
  sell-side reference of the same draw; a group with no reference at all is reported as a failure, not skipped. The scan
  is repeated after the reruns; every scored run must then be within one float32 step of its reference, with no group
  left without one.
- NQ-HO40 is scored again after the reruns; the other seven tasks' scores do not use these runs and are unchanged.
- Everything else (tasks, draws, seeds, tiers, metrics, tests B1-B10, Holm correction, tolerances, readings fixed in
  advance, the scorer) is unchanged.
