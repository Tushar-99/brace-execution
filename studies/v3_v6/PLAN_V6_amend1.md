# PLAN v6, amendment 1: CRYPTO assets and build (before any crypto ten-level book, window or run)

Written 21 Dec 2026, after PLAN_V6_benchmark.md (05e9e579) and before any CRYPTO code, book, window or evaluation.

## What is found

The crypto events of the study (brace.data.tardis_v2, v2 market root, K = 3) bin the first K raw price ticks on each side
into K coarse levels of width w (the day's median spread in ticks; w = 1 when it is at most 1.5 ticks). When w = 1 a raw
tick is a coarse level, and a ten-level build (the same code with K = 10) gives coarse levels 1-3 equal to the registered
ones (raw tick i maps to coarse level >= i + 1). When w > 1 the registered three coarse levels hold only the first three
raw ticks, so no ten-level book can agree with them: gate G1 would fail by construction, not by error.

Coarse tick w on the six test days (meta_<asset>.json, by_day):
- w = 1 on all six days: BF-BTC, BF-ETH, BF-SOL (Binance USD-M futures), BN-BTC, BN-ETH, BN-SOL (Binance spot), DB-BTC,
  DB-ETH (Deribit perpetuals).
- w > 1 on at least one day: CB-BTC (41-275), CB-ETH (1-14), CB-SOL (2 on 2026-10-01), DB-SOL (1-3).

## Change

- CRYPTO = the 8 assets with w = 1 on every test day: three venues (Binance USD-M futures, Binance spot, Deribit), BTC /
  ETH / SOL (Deribit: BTC, ETH). Coinbase and DB-SOL are not part of the task; this is stated wherever CRYPTO is reported.
- Registered events: the study's v2 crypto events of these assets, unchanged (linked, not rebuilt). Tables: built from
  their test split (brace.calib.fit.build_tables, constants only), as for the other tasks.
- Deep book: brace.data.tardis_v2.crypto_day and day_frame with K = 10 on each test day, row for row against the
  registered events (same tick inference: the first available day's book file). G1 as before (levels 1-3 equal on every
  test-split row, difference 0; time offsets constant). Train-split rows (Apr-May constants) are not replayed and get no
  deep book.
- Everything else (draws rp_cr, b, c with seeds 75001-3, tests B9-B10, leaderboard) is unchanged.
