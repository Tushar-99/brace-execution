# PLAN v6, amendment 2: gate G3 across CPU instruction sets (before any benchmark evaluation run)

Written 21 Dec 2026, after PLAN_V6_benchmark.md (05e9e579) and PLAN_V6_amend1.md (98bfe592), and before any UrgencyBench
evaluation pack has run (the 120 packs never started: they depended on the failed check below).

## What is found

Gate G3 of PLAN_V6 says the benchmark evaluator (ub_eval.py) reproduces stored runs exactly. It was checked on task IEX-25,
draw rp_u25, setting a14, against the stored V4C runs (made on n195, Xeon Silver 4514Y, AVX-512), for TWAP
(run:twap@qrr_s0), the TWAP + SNES overlay (trun:ov_twap_snes_s0) and its clone (cloneG:ov_twap_snes_s0), 4,096 orders each.

- Run on n153 (Xeon E5-2640 v4, AVX2; eval 191595, check 191596): not exact. Largest per-order cost difference 5.1e-5 hs
  (TWAP), 6.1e-5 hs (overlay), 1.22e-4 hs (clone); largest holdings difference 2.4e-7 (fraction of the order). Effect on
  the reported statistics: mean cost differs by at most 4.8e-7 hs and CVaR95 by at most 1.1e-6 hs.
- The same code on n166 (Xeon Gold 6226R, AVX-512; eval 191739, check 191740): exact, difference 0 for all three on every
  order and in holdings.

So the code is identical; the difference comes from the CPU instruction set (float32 vectorised arithmetic rounds
differently on AVX2 and AVX-512 nodes). The cluster partition mixes both node classes and the benchmark cannot run on
AVX-512 nodes alone in reasonable time.

## Change

- G3 has two parts.
  - G3a (code identity): exact reproduction (difference 0) on a node with the stored runs' instruction set (AVX-512).
    Passed for IEX-25 (191740). The NQ check (191727/191728, on n166, the node class of the stored rp_nq runs) must also
    be exact.
  - G3b (across instruction sets): a run on any node class is accepted if, against a reference run of the same policy,
    draw and setting, the per-order cost difference is at most 1e-3 hs and the holdings difference at most 1e-5. The
    observed values above (1.22e-4 hs, 2.4e-7) are within this.
- Benchmark runs may use either node class. The host of every run is logged (pack logs and the run's log line).
- Reported numbers keep two decimals. A reported statistic within 1e-3 hs of a decision threshold (0 for frontier
  regret D; TWAP's CVaR95 or the clone's CVaR95 for the CVaR tests) is flagged as not resolved by the replay, whatever its
  sign.
- Any statement that two policies act identically (for example an SNES seed whose weights are all zero acting as its
  base schedule) is judged from the policy's parameters, not from equality of costs across nodes.
- Everything else (tasks, draws, seeds, tiers, metrics, tests B1-B10, Holm correction, readings fixed in advance) is
  unchanged.
