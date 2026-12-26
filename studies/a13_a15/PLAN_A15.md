# A15: confirmatory test of BRACE's held-out-stock tail benefit on the fresh days (written before any A15 job)

Written 2026-11-28 ~17:50 IST, before any A15 evaluation; hash in `PLAN_A15.sha256`. Single-author registration by the
first author's analysis session (not co-signed).

**Already known when this was written:**
- On the 11 old recorded-flow sets, CVaR95(`brace`) - CVaR95(`stack@qrr`) is lower on 36 of 63 study sets after BH and
  higher on none (E7e).
- On recorded flow, only the two held-out-stock replay sets survive BH: rp_heldout_test -9.86 hs, rp_heldout_oot
  -10.77 hs.
- On the fresh days, `brace`'s pooled cost over all 16 stocks (E5) and its order mix are known.

**Not known:** any fresh-day result of `stack@qrr`, and any per-stock or held-out-stock fresh-day result of `brace`.

## Hypothesis H_B (primary, one test)
On the fresh IEX days (2026-06-15..11-13), restricted to the four held-out stocks (AMD, META, INTC, NVDA; never traded
in training or used for selection), the adversarially trained policy has a lower tail than the identical training
without the adversary:

    CVaR95(brace) - CVaR95(stack@qrr) < 0,

with CVaR95 over the pooled orders of the four window draws rp_fresh, rp_fresh2, rp_fresh3, rp_fresh4.
- Seed means (5 vs 5).
- Bootstrap: the 107 days resampled (shared by both arms and all draws), seeds resampled within arm, 10,000 resamples.
- One-sided p, alpha 0.05. One primary test, no multiplicity correction.
- Prediction: supported (the old-set effect on held-out stocks is -10 hs).

## Secondary (descriptive)
- The same contrast on the 12 training stocks and on all 16 stocks.
- Mean-cost differences.
- Both arms against TWAP on the held-out stocks.

## Execution
Replay with the registered rule, CPU, the study's draws and warm-up. Evaluated in `out/F15/<draw>/`:
- `brace` s0-4 and `stack@qrr` s0-4 on each of the four draws.

If a draw is incomplete by 2026-11-29 06:00 IST, H_B uses the complete draws, always including rp_fresh.
