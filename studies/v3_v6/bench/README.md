# UrgencyBench v1

A benchmark for learned order execution on recorded order flow. It asks one question of an execution policy: **does it
beat urgency?** A policy that trades faster than TWAP lowers its tail cost the same way any faster schedule does. The
benchmark therefore compares every policy with the whole frontier of classical schedules (TWAP and Almgren-Chriss at
fourteen urgencies), not with TWAP alone, and with a deterministic schedule that trades at the policy's own speed.

Rules, tasks and tests were fixed before any benchmark result was computed (`PLAN_V6_benchmark.md`, sha256 `05e9e579`).
Seven amendments, each hashed before the runs it governs: `98bfe592` (CRYPTO assets), `9dfdd5bd` (reproduction across
CPU instruction sets), `06488050` (read-back of saved deep books; CRYPTO rounding tolerance), `b22f507f` (rebuild and
bitwise comparison when a book behind stored runs fails the read-back), `39c2b8b1` (GPU runs only after a reproduction
gate; the gate failed for adaptive policies, so every run is on CPUs), `508fc2d7` (runs made on CPUs without AVX2 are set
aside and made again; a second results store), `9e005bab` (one buy-side group of such runs that the scan had left without
a reference; scan corrected). The reference leaderboard
is in `LEADERBOARD.md`; file digests of every task are in `tasks.json`.

## 1. Tasks

A task is a venue, its assets and its test days. Each is replayed on its own recorded ten-level order books.

| Task | Venue | Assets | Test days | Draws (seeds) | Overlap with the reference methods' training data |
|---|---|---|---|---|---|
| IEX-25 | IEX | 16 large US stocks | 97 days, Jan-Oct 2025 | rp_u25, b, c (2971, 52971, 52972) | none |
| IEX-26 | IEX | the same 16 | 107 days, Jun-Nov 2026 | rp_fresh2, 3, 4 (2914-2916) | none |
| NQ | Nasdaq | the same 16 | 19 days, 2019-2026 | rp_nq, b, c (61001-3) | 11 days are training / validation dates of the main study's simulators |
| NQ-HO40 | Nasdaq | 40 other Nasdaq stocks | 8 days, Dec 2025-Jun 2026 | rp_ho, b, c (71001-3) | none |
| BX | Nasdaq BX | the 16 | 9 days, Dec 2018-Jan 2020 | rp_bx, b, c (72001-3) | same dates as the main study's Nasdaq training days |
| PSX | Nasdaq PSX | the 16 | the same 9 days | rp_psx, b, c (73001-3) | as BX |
| CHIX | CHI-X Canada | 21 Canadian stocks | 22 days, Sep 2020 | rp_cx, b, c (74001-3) | none |
| CRYPTO | Binance spot, Binance USD-M futures, Deribit | 8 coin-venue pairs (BTC, ETH, SOL) | 6 days, first of Jun-Nov 2026 | rp_cr, b, c (75001-3) | none |

The 16 stocks: AAPL, AMD, AMZN, AVGO, CMCSA, CSCO, GOOG, INTC, META, MSFT, NFLX, NVDA, PEP, PYPL, QCOM, TSLA. On
Nasdaq venues Meta Platforms is read as FB before 9 June 2022. Days are every day with books of all the task's assets,
minus early closes (2025-11-28 on Nasdaq). CRYPTO keeps only pairs whose coarse tick equals the raw tick on every test
day (amendment 1): Coinbase and Deribit SOL are excluded.

## 2. Replay

- **Orders.** 4,096 parent sell orders per draw, three draws per task. Each order has a stock, a start time on a test
  day, a horizon and a size (a fraction of the stock's daily volume); all orders carry the study's reference risk
  weight kappa_ref. The orders come from the study's registered sampler with the seeds above, so every policy sees the
  same orders.
- **Book.** The recorded queues of the ten best price levels on each side, rebuilt from order-level data (ITCH-style
  feeds) or level-2 updates (crypto). A market order that walks the book fills level by level. Beyond the tenth level,
  depth is extrapolated at the window's mean visible level size (the "extrapolation rule"). Limit orders fill from the
  recorded flow.
- **Refill.** The policy's own depletion of a level refills with half-life h. The primary setting is h = 0.
- **Costs.** Implementation shortfall in half-spreads (hs) of the stock-day, so that venues and stocks are comparable.
- **Stress settings** (TWAP, schedules and TWAP + SNES only):
  - flat: every share beyond the ten levels fills one tick beyond the tenth, the cheapest any rule can price it;
  - h60: refill half-life 60 s;
  - buy: buying, on books mirrored bid for ask.

## 3. Baselines and metrics

- **Frontier.** TWAP and Almgren-Chriss schedules at kT in {0.25, 0.5, 0.75, 1, 1.5, 2, 3}, each with grid and with
  continuous market orders: 15 schedules.
- **Mean and CVaR95.** For each run: the mean shortfall and the mean of the worst 5% of orders, in hs. A method is the
  average of its seeds, over the three draws.
- **Frontier regret D.** The method's mean minus the mean of the efficient frontier at the method's own CVaR95: the
  schedules that are not dominated, sorted by CVaR95, with linear interpolation. If the method's tail is below every
  schedule's, D is taken at the frontier's low-risk end. D < 0 means the method is cheaper than urgency at the same
  risk. A method is **below the frontier** on a task only if the whole 95% interval of D is below 0.
- **Speed-matched clone.** A deterministic schedule that follows the run's own average inventory path for each
  horizon. If the clone's CVaR95 equals the method's, the method's tail is its speed.
- **Intervals.** Day bootstrap: 10,000 resamples of whole days, drawn jointly for all runs of a draw (seed 20261224),
  then averaged over the three draws. Report levels with their intervals.

## 4. Rules for a submission

1. Do not train, tune or select on any test day of a task. Declare every venue and day used in training; overlapping
   cells are flagged.
2. Report every task in the primary setting, all three draws, with the official scorer. Report all seeds trained.
3. Report mean, CVaR95, D with its interval and the clone's CVaR95, as levels next to TWAP and the best schedule.
4. Tests of a claim are fixed and hashed before the claim's runs; corrections for multiple tests are stated.

## 5. Building the data

Raw data is not redistributed; the scripts rebuild every task from the public sources and check the result.

| Source | Used for | Script |
|---|---|---|
| IEX DEEP+ historical files | IEX-25, IEX-26 | `review_A13/scripts/u25_build.py`, `fresh_build.py`; `v4c_build.py`, `deep_build.py` |
| Nasdaq TotalView-ITCH 5.0 sample files (Nasdaq, BX, PSX) | NQ, NQ-HO40, BX, PSX | `tools/itch_to_lobster.py`; `v5_build.py`, `ub_build.py` |
| Nasdaq Canada CHI-X sample feed | CHIX | `tools/chix_filter.c`; `ub_build.py` |
| Tardis.dev free first-day-of-month files | CRYPTO | `brace.data.tardis_v2`; `ub_crypto.py` |

Gates of every build (results in `tasks.json`):

- G1: the deep book's levels 1-3 equal the registered queues on every replayed row (difference 0), checked in memory
  and again by reading the saved file back (`ub_readback.py`; amendment 3). Build large books in node-local storage
  (e.g. `/dev/shm`) and copy them with a checksum: memory-mapped writes to a shared FUSE file system (here GlusterFS)
  silently lost pages in 8 of the study's books. A book that fails is rebuilt; runs made from it stand only if the
  windows rebuilt from the new book are bitwise identical to those the runs used, else they are rerun (amendment 4;
  `ub_rebuild_cmp.py`, `ub_rb_local.sbatch`, `ub_verify_copy.py`).
- G2: the deep windows equal the registered windows (difference 0).
- G-mirror: the buy books are an exact involution of the sell books and keep levels 1-3. CRYPTO sizes are fractional,
  so float32 rounding leaves a relative difference of up to 1.2e-7 there; the CRYPTO gate allows 1e-6 (amendment 3).
- G3: the evaluator reproduces stored runs exactly on the CPU type that made them (AVX-512); across CPU types per-order
  costs may differ by float32 rounding (observed 1.2e-4 hs) and are accepted up to 1e-3 hs (amendment 2). A statistic
  within 1e-3 hs of a decision threshold is reported as not resolved by the replay.
- CPU class: do not run the benchmark on CPUs without AVX2/FMA (here Xeon E5-2630). Their order sizes differ by up to
  8 float32 steps, and a speed-matched clone moved by up to 2.3 hs per order there (amendments 6, 7). `ub_draw_scan2.py`
  checks every saved run's order sizes against a reference run of the same draw from a known AVX2/AVX-512 host (buy
  groups against the sell side of the same draw); every run must be within one float32 step.
- GPUs: replays of adaptive policies on a GTX 1080 Ti did not reproduce the CPU runs (amendment 5); score on CPUs.
- Known limits of reproduction across CPU types: on CRYPTO, whose costs reach about 7e4 hs, float32 cannot resolve the
  1e-3 hs tolerance, and re-runs agree to float32 resolution (a few orders by up to 0.008 hs; same CVaR95). LNAC (Tier B,
  a recurrent policy with an argmax over price levels) depends on the CPU model: means moved by up to 0.86 hs across
  models, and two of its runs were replaced by re-runs on which three CPU families agree (`out/UB_lnac_replacement.json`).
  Policies whose decisions are discontinuous in their inputs can do this; score a submission on one CPU model, or check
  its runs on two.

## 6. Scoring a policy

A policy is an object with `reset(env)` and `act(env, obs)`. `act` returns, for a batch of orders, an index into the
environment's action table (`env.u_tab` child size, `env.p_tab` price offset: market or limit order). `obs` is the
study's 24-feature state (`brace.sim.env.ExecEnv.obs`): time and inventory left, queue sizes, imbalance, price move,
recent flow, cost so far, kappa and tick size. Then:

```bash
export UB_POLICY=py:mypkg.agents:make           # a factory that returns the policy object
for draw in rp_bx rp_bxb rp_bxc; do                # every draw of every task
  BRACE_ROOT=$(python -c "from ub_registry import TASKS; print(TASKS['BX']['root'])") \
    python ub_eval.py BX a14 $draw 0 1 custom      # the policy and its speed-matched clone
done
python ub_scorecard.py $UB_POLICY                  # -> out/BENCH/scorecards/<policy>.json and a table
```

`ub_score.py` rebuilds the reference leaderboard (`out/UB_results.json`, `out/UB_leaderboard.csv`). Before scoring, run
`ub_integrity.py` (every file decodes, has 4,096 rows, finite costs, the right names and its counts) and
`ub_draw_scan2.py` (CPU class, above).

## 7. Files

- `code/scripts/v3/ub_registry.py`: the tasks.
- `ub_build.py`, `ub_crypto.py`, `v5_build.py`: the builds.
- `ub_eval.py`: the replay.
- `ub_score.py`, `ub_scorecard.py`: the statistics; `ub_leaderboard.py`: `LEADERBOARD.md`.
- `ub_readback.py`: the G1 read-back of a saved deep book; `ub_rebuild_cmp.py`, `ub_rb_local.sbatch`,
  `ub_verify_copy.py`: rebuild, comparison and cross-node check (amendment 4); `ub_manifest.py`: `tasks.json` (digests
  and gates); `ub_progress.py`: finished runs per task.
- `ub_submit_eval.py`, `ub_pack.sbatch`: SLURM packs; `ub_gpu_pool.py` (every line with an unfinished run),
  `ub_pool_cpu.py` / `ub_pool_cpu.sbatch` (a pool of lines shared by many CPU jobs, memory-aware): the pool used for the
  reference runs.
- `ub_draw_scan2.py`: CPU-class fingerprint of every saved run; `ub_integrity.py`: file checks before scoring.
- Results go in `out/BENCH/<task>/<setting>/<draw>/<policy>.parquet`, one row per order (cost, holdings path, child
  orders), with `<policy>.counts.json` (market orders, orders beyond the visible and the recorded book, seconds). While a
  brick of the shared file system was down, runs that could not be saved there went to a second store with the same
  layout (`ub_registry.FALLBACK`); every reader looks in both. The IEX tasks reuse the V4C/V4B TWAP and overlay runs and
  NQ the V5 runs (`ub_score.reuse_dirs`); TWAP's beyond-record share on IEX comes from a re-run (`out/UB_beyond_iex.json`).
