# G3d (amendment 6): G3b-style check on an AVX-only node (n108, Xeon E5-2630, no AVX2/FMA), 25 Dec 2026
Runs on n108 (job 198309, overlap step) vs the stored runs out/V4C/rp_u25 (gated nodes). Tolerance (G3b): per-order cost
<= 1e-3 hs, holdings <= 1e-5. Costs below in hs (is_hs); pairs are [n108, stored]. Machine-readable: results/UB_cpu_checks.json.
(An earlier version of this note quoted the cost column in bps: 3,838 orders > 1e-3 bps, means 29.98 vs 29.93 bps.)

- run:twap@qrr_s0: max |cost diff| 9.16e-05 hs, max |hold diff| 3.6e-07, orders > 1e-3 hs: 0 of 4096; mean 6.9825 vs 6.9825, CVaR95 62.585 vs 62.585 -> within
- trun:ov_twap_snes_s0: max |cost diff| 6.58e-05 hs, max |hold diff| 3.6e-07, orders > 1e-3 hs: 0 of 4096; mean 6.2558 vs 6.2558, CVaR95 57.223 vs 57.223 -> within
- cloneG:ov_twap_snes_s0: max |cost diff| 2.34 hs, max |hold diff| 0.0017, orders > 1e-3 hs: 3669 of 4096; mean 6.9826 vs 6.9695, CVaR95 62.585 vs 62.511 -> FAILS G3b

Result: G3b fails on the AVX-only class (the clone, re-tracked on n108's slightly different order sizes, moves).
Per amendment 6 this is reported only; the rule (AVX-only runs not used, rerun on gated nodes) stands either way.
