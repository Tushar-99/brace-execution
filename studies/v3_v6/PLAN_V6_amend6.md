# PLAN v6, amendment 6: a third CPU class (AVX-only nodes); results stored on a second disk

Written 25 Dec 2026 00:23:40 IST, after PLAN_V6_benchmark.md (05e9e579) and amendments 1-5 (98bfe592, 9dfdd5bd, 06488050, b22f507f,
39c2b8b1), before the final scoring of UrgencyBench and before the reruns this amendment orders.

## What is found

- An interim scoring run (job 198304, test output only) stopped at the scorer's draw-identity check: for IEX-26, draw
  rp_fresh3, run cloneG:ppo_es@qr_s0, the order sizes (q_frac, float32) differ from the reference run by up to 8 float32
  steps (largest relative difference 5.8e-7) in 362 of 4,096 orders; asset and horizon are identical in every order. The
  run was made on n105 (Xeon E5-2630, AVX only: no AVX2, no FMA). Nodes n101-n112 are of this class. Amendment 2 checked
  AVX2 against AVX-512 nodes only; this third class was never checked by gate G3 (G3a/G3b), and the CPU pool of 23 Dec
  placed benchmark lines on it.
- Fingerprint scan of every saved run (ub_draw_scan2.py -> ub_fallback/results/draw_scan2_20261225.json): per draw, the
  sizes are compared with those of a run whose host is known from the pool logs to be AVX2/AVX-512. Of 11,302 saved runs,
  886 differ by more than one float32 step (all by at most 8); every other run is within one step. The host is known for
  10,139 runs and the fingerprint agrees with the host's class for every one of them (no disagreement). The 13 buy-side
  draw groups with no logged host are consistent within one step. The studies before the benchmark (v4b-v5) used no
  AVX-only node (hosts in their logs).
- The 886 runs: CRYPTO a14 (core 1, A 9, B 7), IEX-25 a14 B 46, IEX-26 a14 (A 12, B 89), NQ a14 (A 5, B 87), NQ-HO40 a14
  (A 58, B 318), NQ-HO40 stress core (buy 49, flat 15, h60 49), PSX a14 B 141. No core run of BX, CHIX, PSX, NQ-HO40 (a14)
  is among them.

## Change

- Runs made on AVX-only nodes are not used, whatever their size. The 886 runs listed in the scan file are moved, not
  deleted, to ub_fallback/quarantine_avx_only/ (same layout) together with any clone built from one of them, and are made
  again on AVX2/AVX-512 nodes by the CPU pool. AVX-only nodes (n101-n112) are excluded from every further run.
- A G3b-style check on n108 (TWAP, overlay seed 0 and its clone, IEX-25 rp_u25, against the stored AVX-512 runs) is
  reported with the results; its outcome does not change this rule.
- Before scoring, the fingerprint scan is repeated: every scored run must be within one float32 step of a run on a known
  AVX2/AVX-512 host of the same draw (or of a draw group consistent within one step). The scorer and its draw-identity
  check are unchanged.
- Storage (operational, since 24 Dec 16:00): while a GlusterFS brick is down, a run that cannot be saved under out/BENCH
  is saved in the same layout under /users/home/s24124/ub_fallback/BENCH (NFS home disk); every reader looks in both
  places. The run and its bytes are the same.
- Everything else (tasks, draws, seeds, tiers, metrics, tests B1-B10, Holm correction, tolerances and flags of
  amendment 2, readings fixed in advance) is unchanged.
