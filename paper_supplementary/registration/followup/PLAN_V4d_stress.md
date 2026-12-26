# PLAN v4d: does the 2025 result survive depth pricing, slow refill and buying?

Written 21 Dec 2026 (06:31 IST), before any v4d code was written or run. PLAN_V4c_new_days.md and its results (S1-S3,
out/V4C_results.json) are unchanged and stay reported as they are.

## Why

v4c found TWAP + SNES below the AC urgency frontier on the 97 days of 2025 (real 10-level book). The paper states three
limits of that result, and this round tests each of them once, with the trained policies fixed:
1. **Depth beyond the record.** The worst orders send market orders beyond the ten recorded levels (98.5% of TWAP's
   worst 5% on the first draw). There the replay uses the A14 rule: further levels of the window's mean visible level
   size, one coarse tick apart. The size of the gain may depend on that rule.
2. **Refill.** v4c used h = 0 (the policy's consumed depth refills at once). The measured refill is slow: for 12 of 16
   stocks the depth deficit did not halve within 300 s.
3. **Side.** The policies were trained and tested on selling only.

No training, no selection, no new policy: the ten `ov_twap_snes_s0..9` policies of T20 (seven corrected, three equal to
TWAP), their speed-matched clones (cloneG, rebuilt from each setting's own overlay paths), TWAP and the 14 AC schedules
(kT in {0.25, 0.5, 0.75, 1, 1.5, 2, 3}, grid and continuous market orders): the same 35 policies and the same orders as
v4c, kappa = k_ref.

## Settings

| Setting | Change against v4c | Draws |
|---|---|---|
| flat | every share beyond the ten recorded levels fills at one coarse tick beyond the tenth level (price index 10), with no further walk; h = 0 | 2025 (3), fresh (4) |
| thin | levels beyond the record of 0.5 x the A14 size; h = 0 | 2025 (3) |
| thick | levels beyond the record of 2 x the A14 size; h = 0 | 2025 (3) |
| h10, h60, hinf | refill half-life of the policy's own consumed depth 10 s, 60 s, infinite; A14 rule | 2025 (3) |
| buy | buying: the sell windows mirrored (bids <-> asks, prices negated, every event's side swapped: x1_mirror) and the deep windows mirrored (bid and ask halves swapped); same orders, h = 0, A14 rule | 2025 (3), fresh (4) |

`flat` is the cheapest price any rule can give a share beyond the recorded book (it must trade at least one coarse tick
beyond the tenth level), so it is the rule most favourable to large market orders and hence to TWAP and the fast
schedules. 2025 draws: rp_u25, rp_u25b, rp_u25c (12,288 orders). Fresh draws: rp_fresh, rp_fresh2-4 (16,384 orders).

## Gates (checked before any test is computed; a failure stops the round and is reported)

- **G-path:** under flat, thin and thick the inventory path (`hold`) of every policy equals that of its stored h = 0
  run (out/V4C, out/V4B, out/V4D) exactly: only prices change, so the pairing is intact.
- **G-mirror:** the mirror is an involution on every window file; the mirrored deep windows equal the mirrored
  registered queues on levels 1-3 within 1e-6 (the window gate of v4c). Where a mirrored registered window file already
  exists (rp_fresh_buy, rp_u25_buy), it is compared with the new mirror and the result is reported.

## Tests (once, on the 2025 days, after all runs and gates)

Mean and CVaR95 per run and draw, averaged over the three draws and ten seeds, as in v4c; days resampled jointly and
paired, 10,000 resamples, seed 20261222, one-sided alpha = 0.05, Holm over P1-P6. D is the paper's frontier regret
(a13stats.frontier_D) against TWAP and the 14 AC schedules evaluated in the same setting.

| Test | Setting | Claim |
|---|---|---|
| P1 | flat | D < 0 |
| P2 | flat | CVaR95 of TWAP + SNES below TWAP |
| P3 | h60 | D < 0 |
| P4 | h60 | CVaR95 of TWAP + SNES below TWAP |
| P5 | buy | D < 0 |
| P6 | buy | CVaR95 of TWAP + SNES below TWAP |

Reported beside them, as levels with intervals and without tests: thin, thick, h10, hinf; the clones in every setting;
the fresh-day flat and buy settings (with D and the comparison with TWAP, labelled descriptive); per-draw results.

**Readings fixed now:**
- P1 and P2 supported: the 2025 gain does not come from how depth beyond the record is priced; it remains under the
  pricing most favourable to large market orders. Not supported: the gain depends on that pricing, and the paper states
  the 2025 result as conditional on the A14 rule.
- P3 and P4 supported: the gain holds at the slow refill measured on the data. Not supported: it is an h = 0 result.
- P5 and P6 supported: the correction carries over to buying, although it was trained on selling only. Not supported:
  it is a selling result.
- All six outcomes and all levels go into RESULTS_V4.md and the paper, whatever they are.

## Compute and failures

CPU cluster (lowpr), BRACE_DEVICE=cpu, 2 CPUs per job, each draw and setting split into 5 shards as in v4b/v4c. A run
that fails for a technical reason is rerun unchanged. Any change of plan is written as an amendment before the
affected runs.
