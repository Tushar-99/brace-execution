# BRACE: research handover

Written 26 December 2026. It covers all BRACE work from 10 November to 25 December 2026, from the first study to the
UrgencyBench benchmark. Three other projects of the first author (paired fills, package trades, execution horizon) are
separate and are **not** covered here.

Every number below was copied from a result file, a report or the compiled manuscript; the source is named next to
it. Where information is missing, Section 11 says so. Nothing here is new analysis.

---

## Contents

0. [Read this first](#0-read-this-first)
1. [Problem statement](#1-problem-statement)
2. [Data](#2-data)
3. [Approaches attempted](#3-approaches-attempted)
4. [Implementation](#4-implementation)
5. [Experimental results](#5-experimental-results)
6. [Failures and limitations](#6-failures-and-limitations)
7. [Successful findings](#7-successful-findings)
8. [Alternative approaches to investigate](#8-alternative-approaches-to-investigate)
9. [Roadmap](#9-roadmap)
10. [Reproducibility](#10-reproducibility)
11. [Information that is not available](#11-information-that-is-not-available)
12. [Glossary of names](#12-glossary-of-names)

---

## 0. Read this first

### 0.1 Summary

BRACE is a method for optimal execution (selling or buying a large position over a few minutes). It trains a
reinforcement-learning policy against a constrained adversary inside a calibrated queue-reactive order-flow
simulator. The policy is a bounded residual over a behaviour prior, with a CVaR constraint on implementation
shortfall, and it can be refined by an evolutionary correction (SNES).

The project began as a methods study of BRACE (does adversarial training transfer better to real markets?). Over
seven weeks it became an evaluation study, because the evidence kept pointing one way:

1. **Most of the tail-risk gain of learned execution over TWAP is urgency (trading faster).** Classical
   Almgren–Chriss (AC) schedules reach the same tail at a lower mean cost. None of the 50 learned methods of the main
   audit lies below the AC urgency frontier. A theorem explains why: in the AC model, robustness to a
   relative-entropy adversary is exactly a deterministic AC schedule with higher urgency.
2. **Learning beats urgency in one place we can show.** BRACE's evolutionary correction, placed on TWAP and trained
   on IEX's recorded ten-level book ("TWAP + SNES", the *overlay*), lies below the AC frontier on 97 IEX days it never
   saw. It stays below the frontier under stress tests of depth pricing, refill speed and order side.
3. **That gain is local.** On a benchmark of eight tasks (UrgencyBench), the overlay is below the frontier on 4 of 8
   (IEX ×2, Nasdaq BX, Nasdaq PSX), but not on Nasdaq itself, on 40 other Nasdaq stocks, on CHI-X Canada or on crypto.
   Its tail is lower than TWAP's only on IEX. Two of the ten benchmark tests fixed in advance are supported.

The manuscript of record is `BRACE_v2/final_paper` ("Robustness as Urgency, and Where Learning Beats It", 47
pages). A second manuscript built on the same data, `BRACE_v2/brace_paper` ("BRACE: Insuring Order Execution against
Bad Days", 36 pages, last built 7 Dec 2026), frames BRACE as insurance. It does not contain the v4–v6 results.
**Only one of the two may be submitted** (they share data and results); see Section 0.5.

### 0.2 Status labels

| Label | Meaning |
|---|---|
| **CONFIRMATORY** | A test fixed in a hashed plan before the data it tests were read. Holm-corrected within its family. |
| **EXPLORATORY (fixed in advance)** | Fixed and hashed before its own runs, but after earlier results had been seen. Most of the follow-up programme is in this class. |
| **POST HOC** | Defined after its data or closely related results were seen; reported as such. |
| **DESCRIPTIVE** | No test; levels only. |
| **DONE / PARTIAL / PROPOSED / UNVERIFIED** | Work status. PROPOSED = not run. UNVERIFIED = an idea or hypothesis without a test. |

The plans are internal, time-stamped, SHA-256-hashed files. They were not deposited in a public registry, and only
the A14 plan was approved by the co-authors (by message). Call them **pre-specified (internally registered)**, never
"preregistered"; the papers carry this disclaimer.

### 0.3 Units, metrics and names

- **hs (half-spreads).** Implementation shortfall against the arrival price, divided by half of the day's coarse tick
  in bps. One hs is about half the day's spread. Primary unit. **bps** are reported where they change a conclusion.
- **Mean** and **CVaR95** (mean of the worst ⌈0.05 n⌉ order costs) per run, averaged over training seeds (and over
  draws where there are several). Lower is better for both.
- **Frontier regret D.** The policy's mean minus the mean of the efficient frontier of deterministic schedules
  (linearly interpolated) at the policy's own CVaR95. D > 0: classical urgency reaches the same tail more cheaply.
  D < 0 with the whole 95% interval below 0: **below the frontier**. If the policy's tail is below every schedule's, D
  is taken at the frontier's low-risk end.
- **Speed-matched clone.** A deterministic schedule that holds the run's own mean holdings fraction after each
  decision (cloneG: per horizon; cloneA: per stock and horizon), executed with continuous market orders on the same
  windows. Policy vs clone separates adaptivity from speed.
- **κT_eff.** The AC urgency fitted by least squares to a policy's mean holdings path.
- **Names.** "BRACE policy" = `stack@qr` (the BRACE architecture trained by PPO **without** the adversary). `brace` /
  "BRACE (adversary)" = the adversarially trained version. "BRACE + SNES" = `ppo_snes@qr`. "TWAP + SNES" = the overlay
  `ov_twap_snes`. Some JSON keys and early notes use an older label for the BRACE policy; Section 12 maps every label.
- **Reporting rule used throughout the project:** mean and CVaR95 of each method **as levels, side by side** with TWAP
  and the best schedule. Frontier regret D is acceptable; "method minus TWAP" is not used as a headline. Some
  confirmatory tests (C1, H_A) are defined as differences and are quoted as defined, next to the levels.

### 0.4 Headline numbers

| Claim | Data | Levels (mean / CVaR95, hs) | Status |
|---|---|---|---|
| BRACE policy tail below TWAP (C1) | 107 fresh IEX days, registered 3-level replay | BRACE policy 3.47 / 19.35; TWAP 2.96 / 22.61 | CONFIRMATORY, supported (−3.26 [−4.95, −1.74], Holm p < 0.001) |
| BRACE policy below the AC frontier (C2) | same | D = +0.36 [+0.15, +0.54] | CONFIRMATORY, **not supported** |
| BRACE + SNES tail below its own clone (H_A) | same, 4 draws | 17.16 vs 18.28 (4-draw levels); test −1.12 [−1.62, −0.65] | CONFIRMATORY, supported |
| No learned method below the frontier | 11 recorded-flow replay sets, 50 learned methods | 0 of 50 below; 38 significantly above | EXPLORATORY (predictions fixed in A14) |
| Real ten-level book reverses the tail ordering (V1) | fresh days, h = 0 | TWAP 5.65 / 33.74; BRACE policy 8.51 / 44.25; BRACE + SNES 10.17 / 50.19 | EXPLORATORY, BRACE not below TWAP |
| TWAP + SNES below the frontier on new days (S1) | 97 IEX days of 2025, real 10-level book | overlay 6.09 / 54.19; TWAP 6.50 / 58.41; best schedule (AC κT=1) 6.67 / 57.28; D = −0.584 [−1.284, −0.444] | EXPLORATORY (fixed before the books were built), supported |
| Overlay on the benchmark (B1–B10) | 8 tasks, 12,288 orders each | below the frontier on IEX-25, IEX-26, BX, PSX; tail below TWAP's only on IEX | EXPLORATORY, 2 of 10 tests supported |

### 0.5 Decisions that belong to the authors

1. **Which manuscript.** `final_paper` (evaluation framing, 47 pp, current through 25 Dec) or `brace_paper`
   (insurance framing, 36 pp, current through 7 Dec only). They cannot both be submitted.
2. **Framing.** The insurance framing ("a small premium on typical orders, a large saving on the worst ones") is
   supported against TWAP in a post hoc analysis, but the classical KL-robust AC schedule shows the same profile and
   the frontier test (C2) fails. The evidence is laid out in Section 5.7 and the options in Section 9.1.
3. **Venue and template.** No official CARE 2026 template was found (28 Nov). The papers use a generic `article`
   class; `final_paper/README.md` explains how to switch.
4. **Registration.** Consider depositing `final_paper/supplementary/registration/` on OSF with the submission, and
   co-signing any future plan.
5. **Code.** The v3 code worktree is not committed (19 changed files on top of `bf933e8`). Commit before sharing the
   code.

---

## 1. Problem statement

### 1.1 Objective and motivation

A trader who must sell (or buy) Q shares within a few minutes trades off market impact (selling fast moves the price)
against timing risk (selling slowly leaves the position exposed). Almgren and Chriss (2001) make this a single
urgency parameter that selects a deterministic schedule on a mean–variance frontier. Execution desks judge an
algorithm by the mean and the tail of its implementation shortfall.

RL policies for execution are trained in simulators and usually reported to lower tail risk relative to TWAP.
Because simulators are misspecified, several lines of work train against adversaries or model ensembles, hoping
that robustness carries over to real markets. BRACE was designed in that spirit: a constrained adversary that
perturbs a calibrated order-flow simulator only within plausibility limits, so that the policy is robust without
being trained on implausible markets.

**Original objective (Nov 10–18):** show that constrained-adversary training gives execution policies that transfer
better to held-out days, stocks and simulators than standard training, at lower tail risk.

**Objective as it stands:** determine how much of the reported gain of learned execution is learned
decision-making and how much is urgency; find where learning adds something that classical schedules do not; and
give the field an evaluation protocol and a benchmark that make that distinction routine.

### 1.2 The specific problem

Two evaluation flaws, both common in the literature, turned out to drive most apparent gains:

1. **The urgency confound.** Any schedule that trades faster than TWAP lowers cost dispersion and raises mean cost.
   A tail metric therefore rewards speed whether or not anything was learned. Comparing a policy with TWAP (or one AC
   schedule) cannot separate the two. Remedy: compare with the whole AC frontier (frontier regret D) and with a
   schedule at the policy's own speed (clone).
2. **The replay depth problem.** Replays of recorded order flow do not react to the policy. The original replay
   (the *registered rule*) kept 3 coarse levels per side and filled any market-order volume beyond them at a single
   price just past the window. This caps the cost of large market orders and favours fast policies. Remedy: price
   overflow against deeper books (extrapolated, then the real ten recorded levels) and report sensitivity.

### 1.3 Research questions

As stated in the final manuscript (Section 1):

- **Q1** Do the tail gains of learned policies over TWAP survive a risk-matched comparison with the classical
  urgency frontier?
- **Q2** What mechanism produces them?
- **Q3** Do the main findings replicate on fresh data, under tests specified before those data were read?
- **Q4** How sensitive are the conclusions to the replay's treatment of depth beyond the visible book?
- **Q5** Where does learning add something beyond speed, and where does it not?

### 1.4 Hypotheses, by stage (outcomes in Section 5)

| Stage | Hypotheses (short) | Outcome |
|---|---|---|
| v1 (2012 LOBSTER day) | H1a QR-R fits better than QR and MDQR; H1b impact in band; C1 constrained adversary harmful yet plausible; C3/H2 adversarial training lowers transfer regret; C2/H7 exploitation detectable; H3 residual prior efficient; H4 switching belief helps; H5 κ-conditioned policy keeps CVaR ≤ κ; H6 regret below threshold on every held-out axis | 3 of 9 supported (H1b, C2/H7, H3) |
| N25 (Nasdaq 2025) | PPO→evolution hybrid better than PPO on ≥ 3 of 6 comparisons and not worse on the rest; method search with validation selection | headline not supported (1 of 6); search selected calibrated AC |
| v2 main study | H_DR day randomisation; H8 passive AC with imbalance gate; R1 calibrated AC vs PPO; R2 BRACE vs PPO on unseen simulators and held-out stocks | none supported |
| A13 (fresh days) | C1 BRACE tail below TWAP; C2 BRACE below the AC frontier; six registered predictions (incl. clone share ≥ 70%, adversary raises urgency, random direction reproduces ≥ 50% of the adversary's effect) | C1 supported, C2 not (both as predicted); 5 of 6 predictions met; the random direction reproduced a median of 3%, so direction matters |
| A14 | H_A adaptive tail gain of BRACE + SNES beyond its clone; C1 under a deeper book; frontier audit | H_A supported; C1 reverses under the deep book; 0 methods below the frontier |
| A15 (second paper) | H_B adversary's held-out-stock tail benefit on fresh days | not supported |
| W2 | a BRACE variant without the premium on normal orders (T1–T3, U25) | none supported |
| v3 (V1–V17) | real ten-level book, benchmarks, adversary, prior, training budget, real-book training | 5 of 17 supported (V9, V10, V13, V14, V16) |
| v4 (V18–V20) | SNES overlay on MMM (simulator) and on TWAP (real book) | V20 supported, V18–V19 not |
| v4b/v4c/v4d | overlay replication (R1–R3), new days (S1–S3), stress (P1–P6) | R1, R2, S1–S3, P1–P6 supported; R3 not |
| v5 | overlay on Nasdaq (N1–N3) | none supported |
| v6 UrgencyBench | overlay on five new tasks (B1–B10) | B1, B3 supported |

---

## 2. Data

### 2.1 Sources

| Source | Feed / granularity | Coverage held (as of the last inventory) | Used for | Access |
|---|---|---|---|---|
| Nasdaq TotalView-ITCH 5.0 sample files | order by order | 20 days, 2019-01-30 to 2026-06-12, 153.2 GB | simulator calibration and training (2019–2021), replay sets, NQ and NQ-HO40 tasks | public sample files (emi.nasdaq.com); connections unpredictably fast or slow |
| Nasdaq BX ITCH samples | order by order | 9 days, 2018-12-28 to 2020-01-30, 6.82 GB | BX task | public sample files |
| Nasdaq PSX ITCH samples | order by order | 9 days, same dates, 5.67 GB | PSX task | public sample files |
| IEX DEEP+ (pcap) | order by order (IEX's displayed books are thin) | 481 processed days, Dec 2024 to Nov 2026 (`data/iex/deepplus/*.done`) | replay sets, the 107 fresh days, the 97 days of 2025 (U25), the 99 + 17 W1c training/validation days, IEX-25/26 tasks | **blocked since 17 Nov 2026**: IEX's bucket returns HTTP 401 and its site says historical PCAP data is not available for download; only route is to ask IEX (marketops). Do not work around it. |
| Nasdaq Canada CHI-X sample feed | text feed (layout inferred, verified) | 22 days, 2020-08-31 to 2020-09-30, 16.0 GB | replay set, CHIX task | public sample |
| LOBSTER sample | 10-level book | 1 day, 2012-06-21, 5 stocks | v1 study; one replay set | public sample |
| Tardis.dev free tier | L2 incremental books + trades, first day of each month | Coinbase, Binance futures/spot, Deribit, OKX swap (<2023) for BTC/ETH/SOL; 2,826 further files targeted in `data/raw/tardis_more` (status in `_verified.txt`, `_unavailable.txt`) | crypto replay sets, CRYPTO task | free tier ≈ 35 GB per 24 h (code 277); files saved as error JSON were found and re-fetched |
| Bybit, Bybit spot, OKX, Binance depth archives | daily book snapshots / deltas and trades | e.g. Bybit BTCUSDT perp 1,395 days (2023-01-18 to 2026-11-12, 307 GB) | data survey only (not used in any reported test) | public daily archives, still updating |
| Hugging Face crypto LOB datasets | various | 5 small datasets | survey only | public |

Sizes and day counts are from `BRACE/data/atlas/inventory.json` (written 14 Nov 2026) and the folder listing of 26
Dec; the inventory predates later IEX and crypto downloads. Data were brought up to date to 26 Nov 2026
(`BRACE/scripts/download_watchdog.sh`); 20 IEX weekdays (2025-03-14..20, 2025-12-02/24/26/29–31, 2026-11-16..26)
were never fetched because of the access block.

### 2.2 Preprocessing

1. **Message feeds → books.** ITCH (`tools/itch_filter.c`, `tools/itch_to_lobster.py`), IEX DEEP+
   (`tools/iex_filter.c`), CHI-X (`tools/chix_filter.c`) and Tardis (`brace.data.tardis_v2`) are rebuilt into a
   LOBSTER-like message + book format.
2. **Session.** 09:30–16:00 New York, with the first and last 15 minutes dropped. Early closes (2025-11-28) use a
   per-day session end.
3. **Coarse book (registered setting).** K = 3 coarse price levels per side. The coarse tick is set from each day's
   own median spread, with hysteresis (fraction 0.15); stocks with a median spread above 1.5 ticks are "small tick".
   Queue and event sizes are normalised by the day's own average event size (`src/brace/data/itch.py`
   `process_asset`, `src/brace/calib/fit.py`). This per-day normalisation was introduced in v2 because stock splits
   (AMZN and GOOG 20:1, NVDA, TSLA, AVGO, AAPL) and spread changes from 2019 to 2026 broke the constants fixed on
   training days in N25 (INTC moved from about 40 to 107–125 USD).
4. **Ten-level books (follow-up).** For the real-book work the ten displayed levels per side were rebuilt for every
   event from the raw feed (`code/scripts/v3/deep_build.py`, bounded-memory builders `build_win.py`,
   `deep_windows_lowmem`, each verified byte-identical to the full builder). Gate: levels 1–3 equal the registered
   queues on every row (max difference 0 shares). Since amendment 3 of v6, every saved book is also read back from
   disk and checked again (Section 6.3).
5. **Buy side.** A buyer in a book is a seller in the price-mirrored book: swap bids and asks, negate prices relative
   to the window's first price, swap every event's side (`review_A13/scripts/x1_mirror.py`). Validated by an
   independent ask-side re-pricing of two schedules on 4,096 episodes (all within 1e-4 hs).
6. **Windows.** Each evaluation draws parent orders (stock, start time, horizon 3 or 6 min, size log-uniform in
   [0.05%, 0.3%] of daily volume, κ = κ_ref) from a registered sampler with a fixed seed. Every policy sees the same
   windows (common random numbers).
7. **Observation.** 24 features: time and inventory left, queue sizes, imbalance, price move, recent flow, cost so
   far, κ and tick size (`brace.sim.env.ExecEnv.obs`).

### 2.3 Stocks and splits

**Main-study universe (v2, `configs/base.yaml`, roles fixed with seed 20261118):** 16 stocks AAPL, AMD, AMZN, AVGO,
CMCSA, CSCO, FB/META, GOOG, INTC, MSFT, NFLX, NVDA, PEP, PYPL, QCOM, TSLA. Training stocks (12): AAPL, AMZN, AVGO,
CMCSA, CSCO, GOOG, MSFT, NFLX, PEP, PYPL, QCOM, TSLA. Held-out (4): AMD, FB, INTC, NVDA. Untouched (4): ADBE, COST,
MU, SBUX. Forty further held-out Nasdaq stocks (HO40, amendment A9a): ADI, AMAT, APLD, APP, BKR, CIFR, COIN, CORZ,
CRWV, DKNG, DXCM, FISV, FTNT, GILD, HOOD, LRCX, LULU, LYFT, MCHP, MRNA, MRVL, MSTR, NTNX, ON, OPEN, ORLY, PANW, PLTR,
RIVN, SHOP, SMCI, SNDK, SOFI, STNE, TMC, TXN, UPST, WBD, WDC, ZS. CHI-X: 21 Canadian stocks (ABX, BAM-A, BCE, BMO,
BNS, CM, CNQ, CNR, CP, ENB, FTS, MFC, PPL, RY, SHOP, SLF, SU, T, TD, TRP, XIU). Crypto: BTC, ETH, SOL on Coinbase,
Binance USD-M futures, Binance spot and Deribit.

| Role | Days | Venue | Notes |
|---|---|---|---|
| Simulator training | 10 Nasdaq days: 2019-01-30, 03-27, 05-30, 07-30, 08-30, 10-18, 10-30, 12-30, 2020-01-30, 2021-07-13 | Nasdaq | 12 training stocks |
| Validation (snapshot selection only) | 2021-08-13, 2025-11-28 (early close) | Nasdaq | |
| Test week | 2025-12-08 to 12-12 | Nasdaq, IEX | replay sets; 9 of 11 replay sets share these and the later-test dates |
| Later test | 2026-05-15, 05-18, 06-12 | Nasdaq, IEX | |
| CHI-X replay | 12 days of Sep 2020 | CHI-X | replay set (the CHIX task uses all 22) |
| LOBSTER | 2012-06-21 | Nasdaq | replay set |
| **Fresh days** (confirmatory) | 107 IEX days, 2026-06-15 to 2026-11-13 | IEX | 16 stocks; 4,096 orders per draw; draws rp_fresh, rp_fresh2–4 (seeds 2914–2916 for 2–4); read only after plan A13 was hashed |
| **U25** ("days of 2025") | 97 IEX days, Jan–Oct 2025 (every second day not otherwise used) | IEX | `review_A13/roots/u25`, `u25_days.json`; windows rp_u25 (seed 2971), b, c |
| W1c training / validation (real-book training only) | 99 IEX days 2025-12-15..2026-05-14 / 17 days 2026-05-19..06-11 | IEX | `brace_v3/roots/w1c` |
| UrgencyBench | see Table 2.4 | 8 tasks | |

The study's last day of any kind before the fresh days was 12 June 2026. The fresh days were never used for training,
tuning or selection. The U25 days had been used once (W2 evaluation of BRACE variants and MMM, 3-level replay) before
the follow-up replayed them on the real ten-level book.

### 2.4 UrgencyBench tasks (`brace_v3/bench/README.md`)

| Task | Venue | Assets | Days | Draw seeds | Overlap with training data | Share of TWAP market orders beyond 10 levels |
|---|---|---|---|---|---|---|
| IEX-25 | IEX | 16 US stocks | 97, Jan–Oct 2025 | 2971, 52971, 52972 | none | 22.8% |
| IEX-26 | IEX | same 16 | 107, Jun–Nov 2026 | 2914–2916 | none | 20.0% |
| NQ | Nasdaq | same 16 | 19, 2019–2026 | 61001–3 | 11 days are main-study simulator training/validation dates | 13.2% |
| NQ-HO40 | Nasdaq | 40 other stocks | 8, Dec 2025–Jun 2026 | 71001–3 | none | 2.2% |
| BX | Nasdaq BX | the 16 | 9, Dec 2018–Jan 2020 | 72001–3 | same dates as Nasdaq training days | 8.2% |
| PSX | Nasdaq PSX | the 16 | the same 9 | 73001–3 | as BX | 7.4% |
| CHIX | CHI-X Canada | 21 stocks | 22, Sep 2020 | 74001–3 | none | 0.0% |
| CRYPTO | Binance spot, Binance USD-M, Deribit | 8 coin–venue pairs | 6, first day of Jun–Nov 2026 | 75001–3 | none | 20.5% |

Every task: three draws of 4,096 selling orders (12,288 per task), the recorded ten-level book, the extrapolation
rule beyond it, h = 0. CRYPTO keeps only pairs whose coarse tick equals the raw tick on every test day (Coinbase and
Deribit SOL excluded, amendment 1).

### 2.5 Data limitations

- **Thin books, few venues.** IEX's displayed books are thin; under the real ten-level book 40–53% of fresh-day orders
  still send a market order beyond the ten recorded levels, where depth is extrapolated.
- **Fresh in time, not in stocks or venue.** The fresh days and the U25 days are the same 16 stocks on IEX.
- **Few independent days.** Nine of the 11 replay sets share 8 dates; they are not 11 confirmations. Hence the day
  bootstrap.
- **BX/PSX/NQ overlap.** BX and PSX days coincide with the Nasdaq training dates (different venues, same market
  days); 11 NQ days are training/validation dates.
- **No new IEX data.** The access block removes the natural source of further fresh days.
- **Crypto.** Six sessions; ticks differ by orders of magnitude, so hs cannot be pooled across books (bps used in the
  extension); costs reach about 74,000 hs, below float32 resolution of a 1e-3 hs tolerance.
- **Licences.** Redistribution is governed by each provider's terms (author to-do in the paper README).

---

## 3. Approaches attempted

### 3.1 Chronology

| Dates (2026) | Stage | Folder | Plan (sha256 prefix, IST time) | Question | Outcome | Status |
|---|---|---|---|---|---|---|
| 10–11 Nov | v1: BRACE as designed (experiments E0–E15) | `/wd/users/s24124/BRACE` | `configs/prereg.yaml` | does constrained-adversary training transfer better? | 3 of 9 claims supported; the adversary gate failed (0 of 14 configurations) | DONE |
| 11 Nov | v1 follow-up (FU1–FU6) | same | `configs/followup_prereg.yaml` | re-test after audit (belief fix, more seeds, attack replication) | weakens BRACE's one favourable result | DONE |
| 12–13 Nov | N25 part 1: Nasdaq 2025, PPO→ES hybrid | `/wd/users/s24124/BRACE_N25` | `configs/n25_prereg.yaml` (+4 amendments) | is PPO then evolution better than PPO? | 1 of 6 comparisons better (rule needed 3) | DONE |
| 12–13 Nov | N25 part 2: method search (42 candidates, stages A–C) | `BRACE_N25_P2` | `configs/n25_search.yaml` | best method by validation score | calibrated AC selected | DONE |
| 13–14 Nov | N25 stage D (corrections on AC, seed ensembles, 5 fresh stocks) | `BRACE_N25_P2D`, `BRACE_N25F` | `stage_d` block, `logs/stage_d_prereg.sha256` | can anything beat AC on fresh stocks? | AC selected again; limit-order schedules far cheaper on NVDA/TSLA (unregistered) | DONE |
| 14–18 Nov | data completion and survey | `BRACE/data` | — | all free order-book data | Section 2 | DONE |
| 18–22 Nov | v2 main study (16 stocks, 20 days, 64 methods) | `BRACE_v2/full_implementation` | `configs/v2_prereg.yaml` (18 Nov) | H_DR, H8, R1, R2 | none supported; simulators misrank mean cost | DONE |
| 19–22 Nov | v2 amendments A6–A12 | same; `BRACE_A11`, `BRACE_A12` | A9..A12 digests in `logs/prereg_A9..A12.sha256` (final 7a2023fc, 21 Nov 06:34:19) | every method on standard benchmarks (A6–A8), 40 more stocks + replay (A9), adversary isolated (A10), per-dataset replication (A11), fill calibration (A12) | Section 5.4 | DONE, EXPLORATORY |
| 23–29 Nov | conference talk (CARE 2026) and co-author documentation | `BRACE_v2/final_presentation` | — | — | talk slide 15 claim later found false | DONE (deck out of date) |
| 27 Nov | independent review of v2 | review notes | — | do the claims hold? | "reject as a methods paper"; urgency hypothesis | DONE |
| 27–28 Nov | A13: review improvements + confirmatory fresh-day test | `BRACE_v2/review_A13` | `PLAN.md` 1a2ca476 (27 Nov 20:37:36) | C1, C2; frontier; clones; adversary direction; deep book | C1 yes, C2 no | DONE |
| 28 Nov | A14: short-run additions | same | `PLAN_A14.md` 0ae60035 (12:01:25) + amend1 56f21449, amend2 1af2a0a8 | H_A; C1 under deep book; 64-method audit; theory; scenarios | H_A yes; C1 reverses under deep book | DONE |
| 28 Nov | κ-input bug found; all fresh-day learned-policy evaluations rerun at κ_ref | `review_A13/out_k18` | `scripts/k18_setup.sh` | — | no conclusion changed | DONE |
| 28 Nov | first manuscript (`final_paper`) and second (`brace_paper`, with A15) | `BRACE_v2/final_paper`, `brace_paper` | `PLAN_A15.md` 5d7eb953 (17:50:02) | H_B | not supported | DONE |
| 28–29 Nov | X1 (buy, size, horizon, VWAP, crypto), X2 (order placement), buy-vs-sell test | `review_A13` | X1 ce07fac3, X2 888b0f94, X1_SIDE add435a0 | does C1/H_A carry over? | carries over except boundaries | DONE, EXPLORATORY |
| 29 Nov | W1 insurance profile (post hoc); W2 BRACE variants + MMM baseline | `review_A13` | W1 04c86c8c; W2 b6024ce9, amend1 9dc3046d, amend2 d8b32fdd | where does BRACE gain? can a variant avoid the premium? | profile shown; W2 tests not supported | DONE |
| 2–7 Dec | v3 limitation-mitigation programme (V1–V14) | `/wd/users/s24124/brace_v3` | PLAN_V3 ce4ad111 + 6 amendments | real book, benchmarks, adversary, prior, budget | 4 of 14 supported (V9, V10, V13, V14) | DONE |
| 3–7 Dec | W1c: BRACE trained on the real ten-level book (V15–V17) | `brace_v3/roots/w1c` | PLAN_V3_W1c dd758928 + 2 amendments | does real-book training help? | V16 yes (vs BRACE), V15/V17 no (vs TWAP) | DONE |
| 19–20 Dec | v4: SNES correction as overlay on MMM / TWAP (V18–V20) | `brace_v3` | PLAN_V4_overlay 7e681aa0 | can the correction improve the best schedule? | V20 yes (TWAP, real book); V18/V19 no (MMM, simulator) | DONE |
| 20–21 Dec | v4b robustness R1–R3; v4c new days S1–S3; v4d stress P1–P6 | `brace_v3` | cbcb5a0d; 306d9932; cce2b4d7 + 80c49f95, ed198b7b | does the overlay result hold? | R1, R2, S1–S3, P1–P6 supported; R3 not | DONE |
| 21–24 Dec | v5: second venue (Nasdaq) N1–N3 | `brace_v3` | PLAN_V5_nasdaq 840f9d8f | does it transfer? | none supported | DONE |
| 21–25 Dec | v6: UrgencyBench (8 tasks, 68 methods), B1–B10 | `brace_v3`, `brace_v3/bench` | PLAN_V6_benchmark 05e9e579 + 7 amendments | a benchmark; the overlay on five new tasks | B1, B3 supported | DONE |
| 25 Dec | final paper update and Overleaf ZIP | `BRACE_v2/final_paper` | — | — | 47 pp, all consistency checks pass | DONE |

### 3.2 The BRACE method (as evaluated)

**Policy.** A bounded residual over a frozen behaviour prior:
π_θ(a | h_t) ∝ exp(ℓ0(a | h_t) + b_π tanh Δ_θ(a | h_t, β_t, κ, c_t, ν)), b_π = 2. The prior ℓ0 = log π0 is fitted by
advantage-weighted regression to experts (TWAP, VWAP, participation of volume, AC at several risk aversions,
placement heuristics), frozen, and mixed with a 2% uniform floor, so every action's log-probability stays within 4
of the prior's. β_t is a belief over 3 latent regimes (switching filter); c_t the accrued cost; ν the tracked
value-at-risk.

**CVaR constraint.** Minimise L(θ, ν, λ) = E[C] + λ(κ)(ν(κ) + E[(C − ν(κ))+]/(1 − α) − κ), α = 0.95
(Rockafellar–Uryasev), by PPO; λ(κ) follows a proportional–integral dual update; ν(κ) tracks VaR; both piecewise
linear in the risk budget κ, which is a policy input (one policy for all budgets).

**Constrained adversary.** During training, Adam ascent on the policy's CVaR over the parameters Φ of a bounded
multiplicative perturbation of the simulator's event intensities, penalised for loss of validation likelihood
(μ_ℓ = 50), for leaving an empirical impact band (μ_I = 5) and for negative round-trip costs (μ_RT = 5); one adversary
step every three PPO iterations. Plausibility is imposed by fixed penalties, not as a hard constraint.

**Simulator.** Queue-reactive (Huang, Lehalle, Rosenbaum 2015): limit orders, cancellations and market orders at the
K = 3 best coarse levels per side with state-dependent intensities. **QR-R** multiplies them by a bounded neural
residual: λ = λ_QR(x) · exp(b tanh(g(x, H) + ⟨ψ, Φ⟩)), b = 1, g a GRU over the event history fitted by maximum
likelihood with the QR core fixed, so e^−1 ≤ λ/λ_QR ≤ e. Other simulator families built for evaluation: Hawkes,
state-dependent Hawkes, MDQR, a generative model, KNN, agent-based (ABM).

**Variants that matter.**

| Name in paper | Code | Seeds | Training |
|---|---|---|---|
| BRACE policy | `stack@qr` | 10 | PPO on the QR simulator, no adversary |
| brace / BRACE (adversary) | `brace@qrr` | 5 | PPO on QR-R with the adversary |
| stack@qrr (twin) | `stack@qrr` | 5 | PPO on QR-R, no adversary (isolates the adversary) |
| BRACE + SNES | `ppo_snes@qr` | 5 | the BRACE policy plus an SNES-searched bounded correction, snapshot chosen on a validation simulator |

**What SNES actually adds (found 30 Nov, not in either paper).** In BRACE + SNES the logits are the frozen PPO
logits + 2·tanh(W [PPO 64-d features, 24 obs, 1]) with W = W0 + κ̃ W1 (3,738 parameters; W = 0 is the PPO policy).
For seeds 3 and 4 the selected snapshot has **W exactly 0**. The only other difference from the BRACE policy is the
observation input ν: the ES stage re-tracks ν under greedy rollouts (≈ 24–25 hs) instead of PPO's stochastic
rollouts (≈ 26–30), and a lower ν means more urgency. Per seed, fresh-day CVaR95 BRACE → BRACE + SNES: s0 18.40 →
16.83, s1 19.60 → 16.49, s2 19.23 → 17.14, s3 21.54 → 17.00, s4 17.10 → 17.21; H_A per seed −1.35, −1.16, −1.19,
−0.87, −1.02. So the zero-weight seeds also show the adaptive gain. **Implication:** part (for two seeds, all) of the
H_A gain comes from the ν recalibration, not from the searched weights. No ablation separating the two has been run
(Section 8, item A1). Source: project notes of 30 Nov; checkpoints in `/wd/users/s24124/BRACE_N25_P2/checkpoints/policies/`.

### 3.3 Comparison set

64 methods in the main audit (63 inherited unchanged from earlier studies + the stack@qrr control); 50 are learned.

- 14 deterministic schedules: TWAP, VWAP, TWAP with limit orders, POV, calibrated AC, passive AC variants
  (`ac_lo`, `ac_lo_imb`), Cartea–Jaimungal, Obizhaeva–Wang, KL-robust AC (`a9_kl` = AC with κT = 4), and others;
- 6 deep-RL methods: PPO, double DQN with and without placement, A2C, a logistic-normal actor–critic (LNAC), recurrent
  PPO;
- 6 robust-RL methods: day randomisation, an EPOpt-style ensemble, posterior ensembles, a RAMBO-style adversary, a
  MOPO-style penalty;
- 7 evolution methods: OpenAI-ES, separable CMA-ES, CEM, GA, ARS, SNES, adaptive AC;
- 23 hybrids (PPO, A2C, DQN or AC followed by an evolutionary correction); 2 seed ensembles; 5 BRACE variants.

Learned methods have 5 seeds (10 for PPO and day-randomised PPO). Schedules were chosen on the training simulator.
**No method was tuned for the evaluation** (A6 rule: equal settings for all methods, nothing tuned only for BRACE).

Strong baselines added later: **MMM**, the CVaR-optimal dynamic policy of Min, Moallemi and Maglaras (2022) adapted
to the task (`review_A13/scripts/mmm_phi.py`; the preprint's b relation is misprinted, b = a(2/9)^(1/3) reproduces its
Table 1), and **continuous-order AC** (not quantised to the action grid). UrgencyBench scores 68 methods: Tier A (8
schedules + 14 learned methods with clones) and Tier B (46 further methods, no clones).

### 3.4 How the evaluation design changed, and why

| Step | Change | Reason |
|---|---|---|
| v1 → N25 | 2012 LOBSTER day → Nasdaq 2025 days | more realistic, current data |
| N25 → v2 | 1 test day → 5 test + 3 later-test days, 16 stocks; per-day normalisation | single-day results were fragile; constants fixed on training days mis-described later days |
| v2 | simulator evaluation → replay of recorded flow | test-period simulators misranked mean cost (Spearman of 64 methods' mean-cost ranks −0.79 to +0.84 across 11 simulator/replay pairs; CVaR ranks 0.77–0.96) and over-filled limit orders (TWAP limit fill rate 0.52 in the simulator vs 0.08 on replay) |
| A13 | compare with TWAP → compare with the AC frontier and clones | urgency confound (review of 27 Nov) |
| A13 | old sets → 107 fresh days under a hashed plan | the old sets had been used for development |
| A13/A14 | registered overflow rule → deep-book sensitivity | 23–47% of market orders overflowed 3 levels; overflow priced optimistically |
| v3 | extrapolated deep book → real ten recorded levels | remove the arbitrary extrapolation where data exist |
| v4 | learned policy → learned correction on the best schedule | if speed explains the tail, learn only what speed cannot express |
| v4c | → 97 new days, books built after the plan | V20/R1 were on the fresh days already used |
| v4d | → stress tests | S1–S3 held only for the extrapolation rule, h = 0, selling |
| v5, v6 | one venue → eight tasks | is the gain IEX-specific? |

### 3.5 Abandoned, superseded or failed approaches

| Approach | When | Why abandoned / outcome | Evidence |
|---|---|---|---|
| Likelihood-only constrained adversary as designed in the original BRACE document | v1 | harmful adversaries were never plausible: likelihood-only adversary does 6.49 hs harm but no probe impact lands in the published band; budget never binds; 0 of 14 (then 0 of 18) configurations pass all checks | `BRACE/REPORT.md` E3, FU4 |
| Ensembles (A3/A4) as main robustness method (the design document's fallback) | v1 | no transfer advantage either | `BRACE/REPORT.md` E4/E5 |
| Switching regime belief | v1 | no post-switch benefit (−0.001 hs, p = 0.96); exact-filter underflow found and fixed, criterion still not met | E7, FU1 |
| One κ-conditioned policy meeting every risk budget | v1, N25, v2 | met on 77% of the κ grid (target 90%); in N25 at most 70% for any method | E8, FU6, N25 risk-budget table |
| PPO → evolution hybrid as the headline (`ppo_es`) | N25 | 1 of 6 registered comparisons; not better than ES alone or matched-compute PPO | `BRACE_N25/report/RESULTS.md` |
| Simulator evaluation as the main evidence | v2 | misranks mean cost; over-fills limit orders | Section 3.4 |
| Claim "tail risk below the schedules on every real-flow set" (talk slide 15) | 27 Nov | false: true only against TWAP and calibrated AC | review of 27 Nov |
| Adversarial training as the source of the tail gain | A13–v3 | acts as urgency; dominated by KL-robust AC; random direction of the same norm does nothing | Sections 5.5, 5.12 |
| Triggered BRACE variants (TWAP until x hs adverse, then BRACE), literature variants (W2) | 29 Nov | selected variant `trig:stack@qr:6` not supported on U25 (T1–T3) | `review_A13/out/W2_u25_results.json` |
| KEEP action (keep a resting order's queue position) | X2 | changes nothing in the coarse book (90% of a passive TWAP's order reaches the forced final sale) | Table 10 of the paper |
| CVaR-optimal prior (W6), VWAP-trained BRACE (W3b) | v3 | no supported gain (V7, V8, V12) | `brace_v3/RESULTS.md` |
| MMM + SNES trained in the simulator | v4 | raises MMM's tail on recorded flow (V18, V19) | `brace_v3/out/T18T20.json` |
| Long-horizon retraining | v3 | pre-specified trigger not met; a 5-update pilot was too small to say anything | `brace_v3/RESULTS.md` §5, `FOLLOWUP_VERIFICATION.md` |
| Depth-refill resilience calibration from the coarse book | A14 | degenerate (the coarse book re-centres); replaced by measured refill half-lives on the ten-level book | `RESULTS_A14.md`, paper §7.1 |
| GPU replays for the benchmark (amendment 5) | 22–23 Dec | adaptive policies failed the reproduction gate on GTX 1080 Ti (costs differed up to 20 hs) | `brace_v3/out/UB_G3c` |
| Simulator evaluation on cluster GPUs (torch 2.1) | 28 Nov | TWAP costs differed by 1.3–6.2 hs from DGX-stored episodes | `review_A13/out/S7_cluster_gpu_gatefail` |
| Runs on AVX-only CPUs (Xeon E5-2630 v1, n101–n112) | 25 Dec | order sizes differ by up to 8 float32 steps; a clone moved up to 2.34 hs per order; 925 runs set aside and rerun | `brace_v3/out/UB_cpu_checks.json` |

---
## 4. Implementation

### 4.1 Code locations

| Code | Path | Version control |
|---|---|---|
| v1 study (2012 LOBSTER) | `/wd/users/s24124/BRACE` (`src/brace`, `scripts/`, `configs/prereg.yaml`) | not git |
| N25 roots (share v1 code and venv; `BRACE_ROOT` selects the root) | `/wd/users/s24124/BRACE_N25`, `BRACE_N25_P2`, `BRACE_N25_P2D`, `BRACE_N25F` | not git |
| v2 main study and amendments A6–A12 | `/wd/users/s24124/BRACE_v2/full_implementation` | git since 27 Nov: `8d5eac7` (snapshot of the code as run), `425a574` (provenance fix), `5a13fb4` (A13 run log), `bf933e8` (comments only) |
| A11/A12 roots | `/wd/users/s24124/BRACE_A11/{iex,chix,nas40}`, `BRACE_A12/{main,iex,chix,nas40}` (+ `_cl` cluster copies, `_orig`) | data roots of the v2 code |
| A13–A15, X1/X2, W1/W2 analysis | `/wd/users/s24124/BRACE_v2/review_A13/scripts` | files; copies in `final_paper/supplementary/analysis` |
| v3–v6 follow-up and benchmark | `/wd/users/s24124/brace_v3/code` = git worktree, branch `v3` of `full_implementation`; scripts in `code/scripts/v3/` (89 files) | **uncommitted**: 19 changed files on top of `bf933e8`. A verified snapshot `brace-v3-verified-20261207` at `e90b274` is recorded in `brace_v3/RESULTS.md`; earlier snapshots in `brace_v3/provenance/` |
| Paper generators and checks | `/wd/users/s24124/BRACE_v2/final_paper/supplementary/` (`make_assets*.py`, `check_consistency.py`) | files |
| Benchmark copy for release | `final_paper/supplementary/bench/` (README, LEADERBOARD, tasks.json, code) | files |

Backup copies made during the 24–25 Dec disk incident (Section 6.3) are in `/users/home/s24124/ub_fallback/`
(`code_backup_20261224`, `code_new`, `paper_sections_bak_20261225`, `paper_generated_bak_20261225`).

### 4.2 Architecture (`src/brace`)

| Module | Role |
|---|---|
| `data/itch.py`, `lobster.py`, `tardis.py`, `tardis_v2.py` | feed readers; `process_asset` builds coarse books with per-day constants |
| `calib/fit.py`, `qr_calib.py`, `seqdata.py`, `pipeline.py` | queue-reactive intensity tables, residual GRU fit, bootstrap refits for the adversary's likelihood budget, per-period constants |
| `sim/core.py`, `sim/env.py`, `sim/factory.py` | GPU-batched queue-reactive simulator; `ExecEnv` (action table `u_tab`, `p_tab`; 24-feature `obs`); simulator families (QR, QR-R, Hawkes, SD-Hawkes, MDQR, generative, KNN, ABM) |
| `policy/prior.py` | behaviour prior fitted by AWR to experts |
| `policy/ppo.py`, `networks.py`, `cvar.py` | PPO with the CVaR Lagrangian; PI dual update for λ(κ); ν(κ) tracking |
| `policy/es.py` | evolution methods (`train_evo`: OpenAI-ES, sep-CMA-ES, CEM, GA, ARS, SNES) and `ESResidualPolicy` (bounded correction of a base policy) |
| `adv/adversary.py` | constrained adversary (likelihood, impact band, round-trip penalties) |
| `baselines/schedules.py`, `learned.py` | TWAP, VWAP, POV, AC (grid and continuous), `ac_lo`, `ac_lo_imb`, Obizhaeva–Wang, Cartea–Jaimungal, KL-robust AC; wrappers for learned baselines |
| `replay/replay.py`, `checks.py`, `eval/replay.py` | registered 3-level replay of recorded flow; replay checks (A9) |
| `eval/fidelity.py`, `impact.py` | simulator realism metrics (Wasserstein, KS), impact probes |
| `exp/methods.py` | method registry (`EVO_METHODS`, hybrids, `stack_dr`) |
| `exp/v2.py`, `a10.py`, `a11.py`, `a12.py`, `job.py`, `common.py` | experiment plans, job runner, policy loading (`load_policy`) |
| `stats/`, `v2report/`, `viz/` | bootstrap statistics, report builders, figures |

Follow-up code (`brace_v3/code/scripts/v3`, selected):

| Script | Role |
|---|---|
| `deep_build.py`, `deep_windows.py`, `build_win.py` | ten-level books and replay windows (bounded-memory builders) |
| `eval_deep.py`, `eval_reg.py` | replay on the ten-level book (refill half-life h, extrapolation/flat rules) and on the registered book |
| `train_v3.py`, `train_cpu.sbatch` | retraining on CPU (equal-budget BRACE, adversary-budget sweep, W6 prior) |
| `w1c_build.py`, `train_w1c.py`, `w1c_select.py`, `w1c_report.py` | BRACE trained by PPO on the real ten-level book (DeepReplaySim) |
| `train_overlay.py`, `v4_final.sbatch`, `v4_report.py`, `v4_frontier.py` | SNES overlays on MMM and TWAP |
| `v4b_eval.py`, `v4c_build.py`, `v4c_report.py`, `v4d_*.py`, `v5_*.py` | overlay robustness, new days, stress, Nasdaq |
| `ptests.py`, `tests.py`, `levels.py` | the registered tests (`ptests.py t5t6 … t15`), mechanism tests, level tables |
| `ub_registry.py`, `ub_build.py`, `ub_crypto.py`, `ub_eval.py`, `ub_score.py`, `ub_scorecard.py`, `ub_leaderboard.py` | UrgencyBench tasks, builds, replay, scoring |
| `ub_readback.py`, `ub_rebuild_cmp.py`, `ub_verify_copy.py`, `ub_integrity.py`, `ub_draw_scan2.py`, `ub_manifest.py` | gates: read-back, rebuild comparison, file integrity, CPU-class fingerprint, digests |
| `ub_pool_cpu.py`, `ub_pool_cpu.sbatch`, `ub_submit_eval.py`, `ub_pack.sbatch` | memory-aware CPU job pools used for the reference runs |

### 4.3 Execution task (registered)

- Sell Q shares over T ∈ {3, 6} minutes in N = 10 decision intervals; Q/V log-uniform in [0.05%, 0.3%] of daily
  volume (shift sets: 0.6%; extension: 1%).
- Action: participation u ∈ {0, 0.5, 1, 1.5, 2, 3} × Q/N and placement (market order, or limit order at one of the
  3 best coarse levels): 21 actions with "wait". X2 added CAP (marketable limit at the best quote, immediate or
  cancel) and KEEP (keep the resting order) = 27 actions.
- Child order capped at half the expected volume of its interval (doubled in the last). Resting orders are cancelled
  at the next decision; any remainder is sold by a forced market order at T. Fees 0.
- Evaluation is greedy. Episodes per evaluation set: 2,048 (replay sets), 4,096 per draw (fresh days, U25,
  benchmark).
- κ_ref = 18.58 (training range 14.9–22.3) for every evaluation of a learned policy.

### 4.4 Hyperparameters (from `full_implementation/configs/base.yaml` unless stated)

| Component | Setting |
|---|---|
| Policy network | hidden 64; residual bound b_π = 2; uniform floor 0.02; AWR temperature 1.0; switching belief with 3 regimes |
| PPO | lr 3e-4, clip 0.2, 4 epochs, 4 minibatches, GAE λ 0.95, γ 1.0, entropy 0.01, value coef 0.5, max grad norm 0.5, 1,024 environments, **20 iterations** (≈ 20,480 simulated orders); 215 iterations for the equal-budget control (V14) |
| CVaR dual | PI update kp 0.05, ki 0.01, kd 0, lr 0.05, 8 κ bins; α = 0.95 (secondary 0.90); κ quantiles [0.55, 0.95] |
| Adversary | every 3 PPO iterations; Adam lr 0.05; 512 environments; μ_ℓ 50, μ_I 5, μ_RT 5; ε multiplier 1.0; target CVaR; constraints likelihood, impact, round trip; probe φ ∈ {3e-4, 1e-3, 3e-3, 1e-2} |
| Impact band | δ ∈ [0.4, 0.7], Y ∈ [0.25, 2.0], linear below 1e-3 |
| Residual intensity model (QR-R) | GRU hidden 32, b = 1, chunk 256, batch 256, 2 epochs, lr 2e-3; 4 day-level bootstrap refits; first 150,000 events per day |
| Simulator | K = 3; event cap at the 0.999 quantile; θ grid 0.2–0.9 |
| SNES correction (BRACE + SNES and the overlays) | population 32; σ0 0.05; η_μ 1; η_σ (3 + ln D)/(5√D); 6,144 orders per generation with common draws; fitness = mean + ρ·(mean over 4 κ bins of max(0, CVaR95 − κ)), ρ = 10, ranks averaged per bin; budget 200,000 orders; 5 snapshots; W = 0 (the base itself) always a selection candidate |
| Overlay specifics (PLAN_V4_overlay) | `ESResidualPolicy`, b = 2, κ interaction on; logits = base one-hot + b·tanh(linear in [base features, obs, 1]); TWAP base = AC with κT = 0.01 (checked equal to TWAP per order on validation); trained on the W1c pool (DeepReplaySim, h = 0, 99 IEX days; one horizon per generation, 6,144 windows); selected on 17 validation days (2,048 windows); seeds 0–9 |
| W1c (BRACE trained on the real book) | arms fine-tuned from the BRACE policy (`ft`) or from the prior (`pr`); dev seeds 0–2; 200 iterations; snapshots every 25; selection on validation CVaR95 → `ft` at iteration 150 (59.39 hs); final 10 seeds |
| Evaluation | 2,048 episodes per replay set; 10,000 bootstrap resamples (2,000 for some A13 analyses) |

### 4.5 Replay rules

| Rule | Where | What happens to market-order volume beyond the visible levels |
|---|---|---|
| Registered (3-level) | all v2/A13/A14 results; "fresh days, registered" | fills at one price, p_ref − (K + ½) coarse ticks, just beyond the window (optimistic for large orders) |
| Deep book, extrapolated (A13 E4, A14 F1) | §6.7 of the paper | walks extrapolated levels of the window's mean visible level size; the policy's own consumed depth is withheld and refilled with half-life h (h = 0: deeper book only) |
| Real ten-level book (v3 onwards) | V1–V3, overlay, benchmark | walks the ten recorded levels, then the extrapolation rule; refill half-life h ∈ {0, 10 s, 60 s, ∞} |
| Flat (v4d stress) | P1, P2, benchmark stress | every share beyond the ten levels fills one tick beyond the tenth (the cheapest any rule can price it) |
| Trade-through (A12, X2) | limit-order sensitivity | resting orders fill at their price when the price moves through them, before being dropped |

In every rule the market does not react to the policy (no persistent impact except the policy's own depletion), the
recorded prices and resting orders stay as recorded, and limit orders join the back of their recorded queue and fill
from recorded market orders.

### 4.6 Statistics

- **Two-way bootstrap** on recorded flow: trading days resampled within period (the same draw for every set sharing a
  day) and training seeds within method; every statistic, including the frontier, recomputed per resample.
- **Fresh days and later work:** day-clustered paired bootstrap, 10,000 resamples, days shared by all window draws.
- One-sided p-values are bootstrap tail shares. Holm within confirmatory families; Benjamini–Hochberg for exploratory
  families over methods or scenarios; White's reality check for the best of 19 BRACE-stack variants.
- **Reproduction gate:** every re-evaluation of a stored run must reproduce per-order costs within 1e-4 hs (largest
  observed cross-node difference 2.3e-5 hs); in UrgencyBench, exact on the CPU type that made the run and within
  1e-3 hs per order across CPU types (amendment 2).
- **Permutation test** for V13 (exact, 184,756 splits of 10 + 10 seeds).

### 4.7 Compute

| Resource | Limits | Used for |
|---|---|---|
| IIT Mandi HPC cluster, SLURM CPU partitions `lowpr`, `week` | 300 CPUs and 50 jobs per user; memory not tracked (place large jobs by hand on big-memory nodes, e.g. n166, n174, n194); `lowpr` jobs can be preempted | all replay evaluation; v3–v6 training (CPU); UrgencyBench |
| Cluster GPU partition `gpuq` (GTX 1080 Ti, Quadro GP100) | several nodes with dead fans or broken GPUs (n70, GPU 0 on n65/n72); GP100 GPUs bound to one core | v1, N25, A11/A12 training |
| NVIDIA DGX B200 | one job per QoS: full 24 CPUs, medium 12, small 6; torch ≥ 2.7 (cu128) | v2 simulator training and evaluation, N25 part 2, A13 E3/E6 |
| Login node n65 | a reaper kills compute processes older than about 30 minutes; the only node with a fast internet link | downloads, short tests only |

Measured costs where recorded: v1 ≈ 63 GPU-hours of training (36 for 91 BRACE-stack runs); N25 evolution runs ≈ 1.7
h each (3 per GPU), deep-RL ≈ 0.5 h; v2 training needs 15–25 GB host RAM per process; equal-budget BRACE (215 PPO
iterations) 3.4–4.2 h per seed on CPU; W1c ≈ 4 min per iteration on CPU (≈ 13 h per 200-iteration run); MMM + SNES
5–8 min per generation; UrgencyBench runs up to ≈ 4,500 s each (CRYPTO, NQ) and ≈ 2,500 s (NQ-HO40); the benchmark
needed 11,109 runs, plus 925 reruns (CPU class) and 188 reruns (lost count files). Totals for v2, A11 and A12 were not
summed (Section 11).

### 4.8 Software

- Python 3.11 venv `/wd/users/s24124/BRACE/.venv/bin/python` (system python on n65 is 3.6; do not use it for analysis).
- PyTorch 2.1.2+cu121 on the cluster (as pinned in `requirements.txt`); PyTorch 2.7.1+cu128 and NumPy 1.26.4 on the
  DGX (B200 needs torch ≥ 2.7). The v2 main study was trained with 2.7.1 although `requirements.txt` pins 2.1.2; a
  DGX `pip freeze` was saved in A14 (F5).
- LaTeX: TinyTeX (TeX Live 2026, pdfLaTeX) at `/users/home/s24124/.TinyTeX/bin/x86_64-linux`; tectonic + poppler in
  `/home/s24124/texenv`.

---

## 5. Experimental results

All costs in hs unless stated. Intervals are 95%.

### 5.1 v1: BRACE as designed (2012 LOBSTER day; `BRACE/REPORT.md`)

| Claim | Experiment | Result | Verdict |
|---|---|---|---|
| H1a QR-R fits held-out flow better than QR and within tolerance of MDQR | E1 | +3.54 log-likelihood per event over QR, but −1.23 vs MDQR (tolerance −0.1) | not supported |
| H1b QR-R meta-order impact inside the published band | E2 | δ = 0.68 [0.56, 0.94] | supported |
| C1 constrained adversary harmful yet plausible (gate) | E3 | 0 of 14 configurations pass | not supported |
| C3/H2 adversarial training lowers held-out transfer regret | E4, E5 | BRACE (revised) ranks 50 of 66 on held-out regret | not supported |
| C2/H7 exploitation detectable (AUROC ≥ 0.80) | E6 | train–test gap AUROC 1.00 held out (0.95 overall); partly structural (label and signal share a term) | supported |
| H3 residual over the prior efficient and non-inferior to the best expert | E10 | 2.04 vs 2.15 hs, non-inferiority p < 1e-12 | supported (weak on learning speed) |
| H4 switching belief beats memory after regime switches | E7 | −0.001 hs, p = 0.96 | not supported |
| H5 one κ-conditioned policy keeps CVaR ≤ κ on ≥ 90% of the grid | E8 | 77% | not supported |
| H6 regret below threshold on every held-out axis | E9 | fails crypto | not supported |

Other v1 findings: training against an adversary bought robustness to a post-hoc attack (unconstrained attacker:
+13.8 to +23.8 hs on other methods, −0.36 on BRACE), but the follow-up with 3 × 3 seeds did not replicate this
(BRACE 11.26 [2.08, 26.87]; no Holm-adjusted difference). Follow-up FU5 with 10 seeds: transfer regret stack@qr 0.28,
ensemble 0.43, stack 0.44, parametric 0.52, BRACE 0.56 hs (BRACE significantly worse than 3 of 4).

### 5.2 N25: Nasdaq 2025 (`BRACE_N25/report/RESULTS.md`)

Training 8–10 Dec 2025, validation 11 Dec, test 12 Dec; later months 15/18 May and 12 Jun 2026; training stocks INTC,
AAPL, GOOG; held-out MSFT, AMZN. Simulator evaluation.

| Method | Test day mean / CVaR | Later months mean / CVaR | Held-out stocks mean / CVaR |
|---|---|---|---|
| PPO → evolution hybrid (10 seeds) | 10.78 / 32.26 | 18.63 / 55.28 | 14.79 / 40.13 |
| PPO (10) | 11.37 / 34.28 | 19.84 / 59.26 | 15.57 / 42.31 |
| Evolution strategies (10) | 10.84 / 32.53 | 18.69 / 56.46 | 14.83 / 40.25 |
| PPO, matched compute (5) | 10.85 / 32.56 | 18.88 / 55.66 | 14.92 / 40.38 |
| Adversarial BRACE (5) | 11.80 / 34.52 | 20.37 / 61.14 | 15.68 / 42.24 |
| TWAP | 15.08 / 45.85 | 27.18 / 86.67 | 19.46 / 53.45 |
| Almgren–Chriss | 10.75 / 30.27 | 18.59 / 53.80 | 14.65 / 38.61 |

The hybrid was better than PPO on 1 of 6 registered comparisons (later-months CVaR, Holm p 0.029); the rule needed 3.
It was not better than ES alone or than PPO with the same number of simulated orders. In the method search (42
candidates, validation-day selection) the calibrated AC schedule ranked first (validation 11.39 / 34.60) and was
selected; in stage D it was selected again and beat PPO on all 6 seen comparisons and on the 5 fresh stocks. On the
fresh stocks NVDA and TSLA, limit-order strategies (TWAP with limit orders, DDQN placement) were far cheaper
(unregistered). The later-months simulators were poorly calibrated for 4 of 5 stocks (price-move fit loss 1.7–2.8).

### 5.3 v2 main study: registered outcomes (simulators; paper §6.1)

| Test | Result | Verdict |
|---|---|---|
| H_DR day-randomised PPO vs PPO | all six intervals contain zero (test week, mean: +0.05 [−0.13, +0.25]) | not supported |
| H8 passive AC with imbalance gate vs AC | better on 4 of 6 (test week mean −1.83 [−2.25, −1.39]) but worse on later-test mean (+0.50 [+0.12, +0.89]); the rule allowed no worse result | not supported |
| R1 calibrated AC vs PPO | AC worse on 5 of 6 (test week mean +1.10 [+0.99, +1.20]) | not supported |
| R2 BRACE vs PPO on unseen simulators and held-out stocks | inconclusive on all 4 after Holm; BRACE numerically costlier on all 4 (KNN +0.22 [+0.05, +0.42]; held-out +0.53 [−0.69, +1.93]) | not supported |

Simulator miscalibration: TWAP costs 14.24 hs in the test-week simulator and 3.43 hs on replay of the same week.
Across 11 matched simulator/replay pairs, the Spearman correlation of the 64 methods' mean-cost ranks ranges from
−0.79 to +0.84 (negative on 4); for CVaR95 ranks it is 0.77–0.96. **Simulators rank tails, not means**, so the
project moved to recorded flow.

### 5.4 v2 amendments A6–A12 (exploratory; `full_implementation/results/v2/A9–A12.md`)

- **A6–A8**: every method on standard benchmarks with equal settings (Nevmyvaka–Feng–Kearns grid, LOBSTER 2012,
  rank summaries, calibration quality, perturbations, risk-budget control); BRACE not tuned beyond the others.
- **A9**: 40 more held-out stocks and the registered replay of recorded flow on 12 sets (replay checks: 0 event
  mismatches on all sets; replay vs direct max difference ≤ 1.2e-5 hs). On replay most methods cluster near TWAP
  (e.g. TWAP, VWAP and ambiguity-averse AC all 3.43 on the test set).
- **A10** (adversary isolated): brace − stack@qrr on the registered replay sets has a higher mean (+0.54 to +0.92 hs)
  and a lower CVaR95 point estimate on all five replay sets (−1.28 to −10.31). Training on QR-R itself (stack@qrr −
  stack@qr) raises CVaR95 on every replay set (+3.24 to +15.37).
- **A11** (each dataset its own study, 64 methods trained inside IEX, CHI-X and Nasdaq-40): adversary lowers the tail
  relative to its twin on IEX (11 of 13 sets) and Nasdaq-40 (12 of 13), not on CHI-X (0 of 13); P1 (lower mean on
  perturbation sets) not met anywhere.
- **A12** (fill-calibrated simulators; trade-through replay): calibrated brace not cheaper than source brace except
  on IEX; brace never beats calibrated AC on ≥ 2 of 4 trade-through sets (Q4 not met anywhere); adversary lowers the
  tail vs its twin on 11–13 of 13 sets except CHI-X.

### 5.5 Recorded flow: tail gains over TWAP, none over the frontier (A13/A14; paper §6.2–6.4)

Average over the 11 replay sets (2,048 orders each; D with two-way 95% interval):

| Policy | Mean | CVaR95 | D vs market-order AC frontier |
|---|---|---|---|
| TWAP | 2.62 | 24.31 | – |
| AC, κT = 3 | 2.89 | 17.85 | – |
| AC, κT = 4 (KL-robust AC, `a9_kl`) | 3.07 | 16.78 | – |
| AC, continuous orders, κT = 6 | 3.29 | 15.16 | – |
| BRACE policy (10 seeds) | 2.97 | 19.97 | +0.21 [+0.08, +0.33] (positive on all 11 sets) |
| BRACE + SNES (5) | 3.33 | 16.57 | +0.11 [+0.08, +0.29] |
| brace, adversarially trained (5) | 3.24 | 22.81 | +0.60 [+0.39, +0.77] |

- **Frontier audit (64 methods, BH-corrected):** 0 of 50 learned methods below the AC frontier; 38 significantly
  above (46 in bps); one AC schedule beats 45 of them on both mean and CVaR95. Every method trained against an
  adversary or for robustness lies above the frontier (RAMBO-style and brace furthest).
- **Reality check:** the best of 19 BRACE-stack variants beats TWAP (17 of 19 better), but against KL-robust AC the
  best gain is +0.21 hs (p = 0.99); in bps 0 of 19 are better.
- **Clones (Table 4 of the paper):**

| Policy | κT_eff | Forced final sale | Clone share of the tail reduction vs TWAP (range over seeds) | Policy − clone, CVaR95 / mean |
|---|---|---|---|---|
| BRACE policy | 2.63 | 9% | 123% (102–212%) | +0.65 / +0.10 |
| BRACE + SNES | 4.69 | 2% | 96% (95–98%) | −0.31 / +0.07 |
| brace | 1.59 | 30% | 140% (58–268%) | +0.81 / +0.00 |
| stack@qrr (no adversary) | 0.00 | 12% | 40% (33–49%) | +0.80 / +0.04 |

- **Adversary direction (three retrained arms of 5 seeds):** on simulators the trained adversary lowers CVaR95 on 6
  of 7 sets; a fixed random direction of the same norm changes it on 0 (median 3% of the effect). On recorded flow,
  adversary vs no adversary: −2.51 [−4.73, −0.36] in CVaR95 at +0.55 [+0.45, +0.65] in mean; random direction +0.08
  [−1.79, +1.88]. The adversarial policy (3.19 / 21.34) is still dominated by KL-robust AC. (These arms were trained
  with the default κ range [2, 10] because of the missing κ file, Section 6.3.)
- **10× PPO budget:** moves along the frontier (mean +0.31 [+0.20, +0.44], CVaR95 −2.36 [−4.71, −0.79]), not below.
- **Theory (paper §4, `review_A13/THEORY_A14.md`, check `out/F6_theory_check.json`):** in the discrete AC model the
  minimiser of the worst-case expected cost over a KL ball is a deterministic schedule, J_ε(x) = A(x) + √(2εV(x)), and
  it is the mean–variance AC schedule whose urgency rises with ε. CVaR over deterministic schedules equals the robust
  problem with ε = k_α²/2 (k_0.95 = 2.063, ε = 2.13). Numerical check: recovers the AC schedule within 9e-8 for nine
  values of ε. The extension to BRACE's penalised parametric adversary is a first-order heuristic, not a theorem.

### 5.6 Fresh days: the confirmatory tests (A13/A14; paper §6.5)

107 IEX days, 4,096 orders; days × seeds bootstrap, 10,000 resamples; κ = κ_ref.

| Policy | Mean | CVaR95 | Test |
|---|---|---|---|
| TWAP | 2.96 | 22.61 | – |
| BRACE policy (10) | 3.47 | 19.35 | **C1** (CVaR95 below TWAP): −3.26 [−4.95, −1.74], Holm p < 0.001 (bps −3.34 [−6.70, −0.46], p = 0.021): **supported**. **C2** (below the AC frontier): D = +0.36 [+0.15, +0.54], Holm p = 1.00 (bps +1.47): **not supported** |
| BRACE + SNES (5) | 3.77 | 16.93 | **H_A** (below its own clone, 4 window draws): −1.12 [−1.62, −0.65], one-sided p < 0.0001 (bps −1.39 [−2.51, −0.35]); mean +0.03 [−0.00, +0.07]; all 5 seeds negative (−1.35 to −0.87): **supported** |
| brace (5) | 3.99 | 22.98 | secondary: its adaptivity worsens its tail (+0.81 [+0.06, +1.63] vs clone) |

Post hoc: against continuous-order AC, BRACE + SNES sits on the frontier (D = +0.32 [−0.11, +0.53]); its CVaR95 is
below every schedule's in only 1% of resamples. MMM (κT = 3), added later, has 3.50 / 15.83 on the same days, below
every BRACE variant.

**Deviation (disclosed in both papers):** the fresh-day root lacked `results/prior/kappa_range.json`, so every
fresh-day evaluation of a learned policy first ran at κ = 6 (outside the training range). After the fix (re-run with
the same windows, draws, code and analyses): C1 −3.58 → −3.26; C2 +0.32 → +0.36; H_A −1.30 → −1.12; H_B −1.00
(p = 0.39) → −3.06 (p = 0.11). No conclusion changed. κ = 6 outputs kept in `final_paper/supplementary/results_kappa6`.

### 5.7 Bad market conditions: the evidence for and against an "insurance" reading

The question "does BRACE work best on the worst days?" has been examined three ways. They agree once one keeps track
of the comparator.

**(a) Against TWAP, on the fresh days (W1, post hoc, descriptive; `review_A13/PLAN_W1.md`, `out/W1_results.json`;
brace_paper §6.2).** Orders split by the price move during the order (quintiles) and by realised volatility
(terciles); cost differences relative to TWAP with days × seeds intervals (2,000 resamples):

| Stratum / statistic | BRACE policy | BRACE + SNES | KL-robust AC (classical) |
|---|---|---|---|
| Median cost | +0.50 [+0.34, +0.64] | +0.81 [+0.65, +0.95] | (in figure) |
| 95th percentile | −1.63 [−2.30, −1.02] | −2.78 [−3.39, −2.06] | (in figure) |
| 99th percentile | −3.71 [−6.31, −1.08] | −7.35 [−10.13, −4.72] | −6.21 |
| Fifth with the largest price fall (avg 15.7 hs adverse) | −1.16 [−1.92, −0.45] | −3.01 [−3.40, −2.63] | −2.68 |
| Fifth with the largest price rise | +2.74 | +5.73 | (in figure) |
| Volatility terciles (mean premium) | +0.26 → +0.74 (premium grows with volatility) | | |

So against TWAP the profile is insurance-like: a premium on typical orders, a saving on the worst ones and when the
price falls during a sale. **But the classical KL-robust AC schedule shows the same profile** (−2.68 in the
falling-price fifth, −6.21 at the 99th percentile), as Proposition 1 predicts.

**(b) Against the AC frontier, on the 11 old replay sets (pre-specified scenarios, A14 amend2; paper Table 22).** 20
scenarios (within-set thirds of realised volatility, price trend, bid depth, imbalance, activity, order size; two
horizons). Frontier regret D:

| Scenario | BRACE policy | BRACE + SNES | brace |
|---|---|---|---|
| volatility, high | +0.23 [+0.08, +0.39] | +0.12 [+0.05, +0.40] | +0.64 [+0.40, +0.83] |
| price trend, falling | +1.94 [+1.35, +2.55] | +0.13 [−0.05, +0.18] | +3.81 [+2.28, +5.40] |
| price trend, rising | +2.11 [+1.05, +2.84] | +4.63 [+4.52, +4.74] | +0.30 [−0.91, +1.67] |
| bid depth, low | +0.28 [+0.11, +0.46] | +0.30 [+0.13, +0.41] | +0.72 [+0.46, +0.92] |
| all 20 scenarios (range) | +0.10 to +2.11 | +0.05 to +4.63 | +0.30 to +3.81 |

No BRACE policy is below the frontier in any scenario after BH correction. In falling prices the BRACE policy and
brace have their **largest** regrets: they sell earlier than TWAP (hence the saving in (a)) but later than urgent AC.

**(c) On the real ten-level book (V1).** TWAP 33.74, BRACE policy 44.25, BRACE + SNES 50.19: the tail advantage over
TWAP disappears and reverses.

**Reading.** BRACE's protection on bad orders is real relative to TWAP under the registered replay, and it is the
protection that any more urgent schedule gives; classical urgency sells the same protection at a lower premium (C2
not supported), and the protection does not survive a deeper book. A pre-specified BRACE variant designed to remove
the premium on normal orders (W2) was not confirmed (Section 5.11).

### 5.8 Depth sensitivity (A13 E4, A14 F1; paper §6.7)

Under the registered rule 23–47% of market orders exceed the three visible levels on the old sets, depending on the
policy. CVaR95 relative to TWAP (%):

| Policy | 11 sets, registered | h = 0 | h = 60 s | Fresh days, registered | h = 0 | h = 60 s |
|---|---|---|---|---|---|---|
| BRACE policy | −17.8 | +5.9 | −0.1 | −14.4 | +40.0 | +3.5 |
| BRACE + SNES | −31.8 | +8.5 | +13.8 | −25.1 | +60.9 | +24.0 |
| brace | −6.2 | +40.6 | +2.3 | +1.6 | +98.0 | +6.4 |

On the fresh days at h = 0 the BRACE policy's CVaR95 is +12.62 hs [+8.75, +17.04] above TWAP's. Post hoc, H_A under
the deep book (h = 0): +0.84 [−1.55, +3.60], 4 of 5 seeds reversed. **Both confirmatory positives (C1, H_A) are
conditional on the registered replay rule.** Caveats: the deep book extrapolates each venue's own mean visible level
size, and IEX's books are thin (for an order routed across venues this overstates impact); the deep book changes only
market orders, not limit fills or prices.

### 5.9 A15 and the 2025 replication (second paper)

- **H_B (A15, `review_A13/PLAN_A15.md` 5d7eb953):** the adversary's tail benefit on held-out stocks, strong in
  development, on the fresh days: −3.06 hs, p = 0.1103 (κ_ref): **not supported**.
- **U25 replication (post hoc; `review_A13/scripts/u25_replicate.py`, `out/U25_replicate_results.json`)**, 97 IEX days
  of 2025, registered replay, selling: BRACE policy 3.44 / 33.82 vs TWAP 3.64 / 48.96 (CVaR p < 0.001); BRACE + SNES
  3.59 / 29.22; KL-robust AC 4.02 / 40.64; calibrated AC 3.62 / 46.30. Buying: BRACE policy 37.69 vs TWAP 39.72
  CVaR95, not significant.

### 5.10 Extension: buying, size, horizon, benchmark, crypto, placement (X1, X2; paper §6.8)

Stored policies, no retraining, the same 107 fresh days; exploratory (single-author plans).

| Cell | TWAP CVaR95 | C1 (BRACE policy, seeds 0–4) | H_A (BRACE + SNES vs clone) | Adversary (brace vs twin) |
|---|---|---|---|---|
| IEX sell, 3/6 min | 22.6 | −3.44 [−5.24, −1.75] | −0.63 [−1.38, −0.09] | −0.34 [−3.46, +3.21] |
| IEX buy, 3/6 min | 25.4 | −4.44 [−6.27, −2.82] | −1.47 [−2.99, −0.36] | −1.27 [−3.93, +1.84] |
| IEX sell, 1%, 3/6 min | 29.3 | +0.53 [−0.03, +1.12] | +0.15 | +4.55 [+2.20, +7.06] |
| IEX buy, 1%, 3/6 min | 30.8 | +0.28 [−0.12, +0.66] | +0.09 | +3.58 [+1.98, +5.25] |
| IEX sell, 15 min | 37.2 | −5.36 [−9.85, −1.63] | −0.40 | −5.81 [−10.21, −0.57] |
| IEX buy, 15 min | 31.4 | −5.67 [−9.40, −2.53] | −0.16 | −4.11 [−8.83, +1.67] |
| IEX sell, 1%, 15 min | 39.7 | −5.73 [−8.09, −3.45] | −0.06 | −1.14 |
| IEX buy, 1%, 15 min | 33.7 | −4.80 [−6.36, −3.16] | −0.22 | +0.91 |
| Crypto (bps), sell / buy | 26.64 bps (TWAP) | −3.69 [−6.44, −1.18] / −3.60 [−7.43, −0.85] | – | −4.89 / −5.71 (intervals reach 0) |

- **Levels on the confirmatory cell:** BRACE + SNES has the lowest tail of the 12 compared methods (16.93 selling,
  18.46 buying, against 17.31 and 19.60 for the most risk-averse grid AC); still on or above the AC frontier.
- **Buy vs sell (post hoc, `PLAN_X1_SIDE.md`):** no difference survives Holm in any of 5 pairs (C1: −1.00 [−2.53,
  +0.59]; H_A: −0.83 [−2.49, +0.57]). Read as "no detectable difference", not "equal".
- **1% in 3–6 minutes is a boundary:** about 65–130% participation; the cap binds, every AC schedule collapses onto
  TWAP, nothing improves on it; under the deep book every learned method is far costlier than TWAP (mean 48.8 vs 60.5).
- **VWAP benchmark reverses the ranking** (fresh days, selling, CVaR95 vs interval VWAP): TWAP 11.76, BRACE policy
  15.98, BRACE + SNES 19.50, KL-robust AC 17.56.
- **Placement (X2):** BRACE retrained with 27 actions is cheaper on average than with 21 in 8 of 8 cells (by 0.32–1.00
  hs) but pays with a higher tail under the registered rule (sell: 3.47 / 26.0 vs 3.79 / 21.6); under the deep book
  it lowers the tail too (buy: −6.56 [−13.13, −0.54]). It uses CAP in 5.6% of decisions and almost never KEEP. Both
  plan predictions were wrong. CAP lowers TWAP's buy mean (−0.21 [−0.40, −0.03]); AC with CAP is cheaper on average than every AC market-order schedule when buying, but leaves about 37% of the order to the forced final sale, so its tail is above the frontier and it loses heavily under the deep book.
- **Overall:** 0 of 60 learned-method tests below the AC frontier after Holm. Under the deep book (Table 7 of the
  paper) every IEX 1% cell reverses (e.g. sell 15 min: TWAP 20.1 / 97.2 vs BRACE policy 31.3 / 195.5).

### 5.11 W2: BRACE variants and strong baselines (29 Nov; `review_A13/PLAN_W2*.md`, `out/W2_*`)

Goal: a BRACE variant that also wins on normal orders. 15 candidates (triggered variants: TWAP until the order is x hs
adverse, then BRACE; literature variants; imbalance-gated variants), selected mechanically on 11-set development
averages; then tested once on U25 (sell and buy). Selected: `trig:stack@qr:6` (dev 2.66 / 24.07 vs TWAP 2.62 / 24.31).

U25 selling, registered replay (levels):

| Method | Mean | CVaR95 |
|---|---|---|
| Selected variant V* (`trig:stack@qr:6`) | 3.27 | 40.54 |
| BRACE policy | 3.44 | 33.82 |
| BRACE + SNES | 3.59 | 29.22 |
| TWAP | 3.64 | 48.96 |
| KL-robust AC | 4.02 | 40.64 |
| Calibrated AC | 3.62 | 46.30 |
| MMM κT = 3 (dynamic) | 3.08 | 24.45 |

T1 (V* mean below the BRACE policy: −0.18 [−0.50, +0.16]), T2 (V* CVaR95 below TWAP) and T3 (V* below the AC grid
frontier: D −0.52 [−1.30, +0.14]): none supported after Holm over 3 tests × 2 sides. The strongest baselines were MMM
(dynamic, κT = 3: U25 sell 3.08 / 24.45, buy 2.80 / 28.42; fresh sell 3.50 / 15.83) and continuous AC at κT = 32.

### 5.12 v3 follow-up, V1–V17 (2–7 Dec; `brace_v3/RESULTS.md`; plan files number them T1–T17)

| Test | Claim | Data | CVaR95 levels | Holm p | Outcome |
|---|---|---|---|---|---|
| V1 | BRACE policy below TWAP | real ten-level book, h = 0 | 44.25 vs 33.74 | 1.00 | not supported (reversed) |
| V2 | BRACE + SNES below TWAP | same | 50.19 vs 33.74 | 1.00 | not supported |
| V3 | BRACE policy below TWAP | same, h = 60 s | 97.76 vs 94.92 | 1.00 | not supported |
| V4 | BRACE policy below TWAP | interval-VWAP benchmark | 15.97 vs 11.77 | 1.00 | not supported |
| V5 | adversary below twin | 2025 days, 3/6 min, sell | 38.02 vs 39.30 | 0.22 | not supported |
| V6 | same | 2025 days, 3/6 min, buy | 39.53 vs 43.30 | 0.097 | not supported |
| V7 | CVaR-optimal prior below the AC frontier | fresh days | 17.05 | 0.19 | not supported |
| V8 | CVaR-optimal prior below TWAP | real book, h = 0 | 49.74 vs 33.74 | 1.00 | not supported |
| V9 | adversary below twin (10 v 10 seeds) | 2025 days, 15 min, sell | 42.53 vs 47.68 | 0.0002 | **supported** |
| V10 | same | 2025 days, 15 min, buy | 48.51 vs 54.90 | < 0.0001 | **supported** |
| V11 | tail falls with adversary budget | fresh days, 5 budgets | ρ = −0.19 | 0.19 | not supported |
| V12 | VWAP-trained BRACE below TWAP | VWAP benchmark | 19.25 vs 11.77 | 1.00 | not supported |
| V13 | adversary below twin under a test-time attack | QR-R simulator, m = 1, 2, 4 | 277.6 vs 1,330.4 (m = 1) | ≤ 0.0005 | **supported** |
| V14 | BRACE + SNES below equal-budget BRACE | fresh days | 16.93 vs 18.25 | < 0.0001 | **supported** |
| V15 | BRACE trained on the real book below TWAP | real book, h = 0 | 40.88 vs 33.74 | 1.00 | not supported |
| V16 | same, below the BRACE policy | real book, h = 0 | 40.88 vs 44.25 | < 0.0001 | **supported** |
| V17 | same, below the validation-best AC | real book, h = 0 | validation chose TWAP: = V15 | – | not supported |

Fresh days on the real ten-level book, h = 0 (mean / CVaR95): TWAP 5.65 / 33.74; AC κT = 1 5.82 / 33.46; AC κT = 3
7.57 / 38.63; AC κT = 6 9.53 / 47.89; MMM 9.79 / 49.72; BRACE policy 8.51 / 44.25; equal-budget BRACE 9.38 / 46.31;
real-book BRACE 6.66 / 40.88; BRACE + SNES 10.17 / 50.19; brace 12.34 / 62.23. At h = ∞ every policy costs about
188–189: size relative to displayed depth, not timing, sets the cost. Measured refill: after large recorded market
sells the depth deficit did not halve within 300 s for 12 of 16 stocks (half-lives CMCSA 0.5 s, NFLX 1.7 s, PYPL
12.9 s, CSCO 29.8 s), so slow refill is the realistic case.

Other v3 observations: the test-time attack hits slow schedules hardest (TWAP 655.7, twin 1,330.4, MMM 1,124.6 at
m = 1) and BRACE + SNES least (59.7); brace (277.6) is robust to its own adversary family but not the most robust.
The V9/V10 adversary effect is horizon-specific (none at 3/6 min) and does not grow with the budget (V11). At 30 and
60 minutes the BRACE policy stays below TWAP (32.66 vs 37.26; 51.59 vs 54.02) but far above MMM (22.64; 33.70) and
BRACE + SNES (23.05; 36.17).

### 5.13 The SNES correction as an overlay (V18–V20, R1–R3, S1–S3, P1–P6)

**V18–V20 (`PLAN_V4_overlay.md`; `out/T18T20.json`).**

| Base | Setting | Base alone (mean / CVaR95) | With the correction | Test |
|---|---|---|---|---|
| MMM, trained in the simulator | fresh days, registered replay | 3.50 / 15.83 | 3.76 / 16.82 | V18 not supported |
| MMM | 2025 days, registered | 3.08 / 24.45 | 3.73 / 30.22 | V19 not supported |
| MMM | fresh days, real book h = 0 | 9.79 / 49.72 | 10.30 / 51.03 | descriptive |
| TWAP, trained on the recorded ten-level book | fresh days, real book h = 0 | 5.65 / 33.74 | 5.58 / 33.41 | **V20 supported** (Holm p 0.004) |
| TWAP | real book, h = 10 s / 60 s / ∞ | 39.85 / 94.92 / 189.30 (CVaR95) | 39.53 / 94.64 / 189.25 | descriptive |

In the validation simulator the MMM correction lowered CVaR95 in all ten seeds (28.19 → 25.79); on recorded flow it
raised it. Three of ten TWAP-overlay seeds kept θ = 0 (TWAP itself).

**R1–R3 (`PLAN_V4b_robustness.md`, post hoc to V20; three new draws of the fresh days, 12,288 orders).**

| Policy | Mean | CVaR95 |
|---|---|---|
| TWAP (= AC κT = 0.5) | 5.93 | 35.41 [33.27, 37.61] |
| AC κT = 1 | 6.10 | 35.10 |
| AC κT = 1, continuous | 6.00 | 34.92 |
| speed-matched clones of the overlay | 5.93 | 35.39 |
| TWAP + SNES | 5.87 | 35.03 [32.94, 37.19] |

R1 (below TWAP) supported, Holm p < 0.0001, lower on each draw and for all 7 corrected seeds. R2 (below its clones)
supported. R3 (lowest tail of a finer AC grid) **not supported** (AC κT = 1 continuous: 34.92 at mean 6.00). Post
hoc frontier regret over all four fresh draws: D = −0.094 [−0.150, −0.057]; clones D = −0.006. Mechanism: a policy's
average inventory path never differs from TWAP's by more than 0.2% of the order; the correction acts on 1.2–5.5% of
orders and there posts on average 1.2 limit orders in place of market orders; those orders cost 9.3 hs on average
against 11.7 under TWAP.

**S1–S3 (`PLAN_V4c_new_days.md`, fixed before any ten-level book of the 97 days of 2025 was built; 3 draws, 12,288
orders).**

| Policy | Mean | CVaR95 |
|---|---|---|
| TWAP | 6.50 | 58.41 [50.87, 68.06] |
| AC κT = 1 (lowest-tail schedule of 15) | 6.67 | 57.28 [50.01, 66.52] |
| AC κT = 1, continuous | 6.58 | 57.59 |
| AC κT = 3 | 8.44 | 60.60 |
| speed-matched clones | 6.49 | 58.37 |
| **TWAP + SNES** | **6.09** | **54.19 [48.21, 61.45]** |

S1 (below the frontier): D = −0.584 [−1.284, −0.444], Holm p < 0.0001 (the overlay's tail is beyond the frontier's
low-risk end, so D is taken at that end). S2 (below TWAP) and S3 (below clones): p < 0.0001. All 7 corrected seeds are
below TWAP on each draw. The correction changes 1.5–5.7% of orders; in every run at least 70% of the net gain comes
from the 20 orders with the largest gains (0.5% of orders), but in all 21 runs more days have a net gain than a net
loss (27–63 against 6–31). On the first draw 98.5% of TWAP's worst 5% of orders (and all of the 20 largest-gain orders
for the two seeds checked) send a market order beyond the ten recorded levels.

**P1–P6 (`PLAN_V4d_stress.md` + 2 amendments; same 2025 draws; no training or selection; Holm over 6).** All
supported.

| Setting | TWAP mean / CVaR95 | Best schedule CVaR95 (κT) | TWAP + SNES mean / CVaR95 | D |
|---|---|---|---|---|
| Extrapolated (S1–S3) | 6.50 / 58.41 | 57.28 (1) | 6.09 / 54.19 | −0.58 [−1.28, −0.44] |
| Flat beyond the record (P1, P2) | 5.71 / 50.79 | 44.31 (3) | 5.28 / 46.24 | −1.07 [−1.59, −0.46] |
| Thick (2×) | 6.07 / 54.43 | 52.13 (2) | 5.65 / 50.05 | −1.05 |
| Thin (0.5×) | 7.36 / 67.08 | 66.62 (1c) | 6.96 / 63.18 | −0.50 |
| h = 10 s | 7.93 / 65.39 | 64.05 (1) | 7.51 / 61.23 | −0.53 |
| h = 60 s (P3, P4) | 18.66 / 121.58 | 120.02 (1) | 18.22 / 117.83 | −0.40 [−0.59, −0.24] |
| h = ∞ | 34.04 / 199.97 | 197.34 (3) | 33.60 / 196.89 | −0.50 |
| Buying (P5, P6) | 6.43 / 56.93 | 55.44 (1.5c) | 6.19 / 54.65 | −0.47 [−0.87, −0.30] |
| Fresh days, flat (descriptive) | 5.27 / 29.10 | 25.87 (3) | 5.19 / 28.55 | −0.09 |
| Fresh days, buying (descriptive) | 5.81 / 35.63 | 35.18 (1c) | 5.72 / 35.23 | −0.14 |

D < 0 with the whole interval on all 29 setting–draw combinations; the tail is below TWAP's on 28 of 29 (exception:
buying on one fresh-day draw, 34.41 vs 34.57). With flat pricing the most urgent schedule (AC κT = 3) has a lower
CVaR95 (44.31) at a much higher mean (6.69 vs 5.28), so the overlay is below the frontier but not the lowest tail.

### 5.14 Second venue: Nasdaq (N1–N3; `PLAN_V5_nasdaq.md`; `out/V5_results.json`)

Nasdaq ten-level books of the same 16 stocks, 19 days 2019–2026, 3 draws, selling, h = 0. TWAP + SNES 3.61 / 30.57
[27.18, 34.06]; TWAP 3.61 / 30.48; clones 30.48; D = 0.004 [0.001, 0.009]. None of the three tests supported (Holm p
1.00). Of 7 corrected seeds, 1 has a lower tail than TWAP, 5 a higher one. Urgency lowers the tail here (AC κT = 2
continuous: 4.08 / 27.32). Not below the frontier with flat pricing, at h = 60 s, or buying. Eleven of the 19 days are
main-study training/validation dates.

### 5.15 UrgencyBench (B1–B10; `PLAN_V6_benchmark.md` + 7 amendments; `brace_v3/out/UB_results.json`)

**The overlay on every task (three draws, ten seeds):**

| Task | TWAP mean / CVaR95 | Lowest schedule CVaR95 (κT) | TWAP + SNES mean / CVaR95 | Clones CVaR95 | D [95%] | Tests |
|---|---|---|---|---|---|---|
| IEX-25 | 6.50 / 58.41 | 57.28 (1) | 6.09 / 54.19 | 58.37 | −0.584 [−1.292, −0.444] | S1 ✓, S2 ✓ |
| IEX-26 | 5.93 / 35.41 | 34.92 (1c) | 5.87 / 35.03 | 35.39 | −0.094 [−0.153, −0.053] | R1 ✓ |
| NQ | 3.61 / 30.48 | 27.32 (2c) | 3.61 / 30.57 | 30.48 | 0.004 [0.001, 0.009] | N1 ×, N2 × |
| NQ-HO40 | 2.01 / 18.86 | 15.02 (3c) | 2.01 / 18.87 | 18.86 | 0.000 [0.000, 0.001] | B5 ×, B6 × |
| BX | 5.52 / 68.51 | 68.38 (0.75c) | 5.31 / 68.11 | 68.21 | −0.229 [−0.324, −0.121] | **B1 ✓**, B2 × |
| PSX | 4.60 / 51.73 | 51.44 (1c) | 4.47 / 51.78 | 51.42 | −0.124 [−0.230, −0.042] | **B3 ✓**, B4 × |
| CHIX | 1.45 / 11.65 | 8.26 (3) | 1.45 / 11.64 | 11.74 | 0.019 [−0.001, 0.066] | B7 ×, B8 × |
| CRYPTO | −32.15 / 7870.58 | 5086.60 (3) | −36.04 / 8396.97 | 7937.71 | −3.88 [−19.92, 37.68] | B9 ×, B10 × |

B1 Holm p < 0.0001; B3 p = 0.009. B2 and B4 (tail below TWAP's on BX, PSX) not supported: on BX and PSX the gain is a
lower mean at TWAP's tail. The plan's pre-fixed reading ("venue-dependent" if below the frontier on fewer than half
of the tasks) does not apply, because it is below on exactly half; the paper calls the gain local. The share of TWAP's
orders beyond the recorded book does not sort the tasks (13% on NQ where it fails, 7–8% on BX/PSX where it does not).

**Leaderboard (68 methods, descriptive, not corrected for the 544 method–task cells).** Methods with the whole 95%
interval of D below zero: IEX-25 1, IEX-26 1, NQ 0, NQ-HO40 0, BX 1, PSX 1, CHIX 5, CRYPTO 6. On the six US equity
tasks the only one is TWAP + SNES. On CHI-X: three rule-based limit-order schedules (`ac_lo`, `ac_lo_imb`, `imb`) and
two Tier B methods (CEM; a BRACE variant whose adversary targets the mean). On crypto: two of the same limit-order
schedules, AC tuned by three evolution methods (AC + CEM in Tier A) and MMM + SNES. Frontier regret D of Tier A
learned methods on IEX-25: BRACE policy 2.75, brace 6.33, BRACE + SNES 4.29, MOPO 0.32, real-book BRACE 0.90, MMM +
SNES 4.32, DDQN placement 15.95, TWAP + SNES −0.58 (full table: paper Table 25; Tier B in `bench/LEADERBOARD.md`).

**Clones.** In 24 of 112 Tier A method–task pairs the method's tail is lower than its clones'. The overlay's clones are
below the frontier on 6 tasks (lowest D −0.058). **MOPO's clones are below the frontier on 5 tasks (D −0.409 to
−0.057) although MOPO itself is below on none**: a deterministic schedule whose inventory path is not of AC shape can
beat every AC schedule, so the AC frontier is not the frontier of all deterministic schedules (Section 8, item A3).

**Stress (descriptive).** The overlay is below the frontier in 11 of 24 task–settings: all three settings on IEX-25,
BX, PSX; flat and buy on IEX-26 (not h = 60 s); none on NQ, NQ-HO40, CHIX, CRYPTO.

**Integrity.** 11,112 stored files pass the integrity check; scan of 12,264 runs clean (each within one float32 step of
a reference run of its draw from a checked node); 925 runs made on AVX-only CPUs set aside and rerun (886 + 4 + 35);
188 runs rerun after their counts files were lost (125 exact, 43 within 1e-3 hs per order, 18 crypto runs to float32
resolution only, ≤ 0.008 hs on ≤ 6 orders); LNAC (Tier B) depends on the CPU model (means up to 0.86 hs apart), two of
its runs replaced; one POV run flips 1 of 4,096 orders across CPU types.

### 5.16 Scorecard

| Family | Tests | Supported |
|---|---|---|
| v1 claims | 9 | 3 |
| N25 headline | 1 (6 comparisons) | 0 |
| v2 registered | 4 | 0 |
| A13/A14 confirmatory (C1, C2, H_A) | 3 | 2 (C1, H_A; both conditional on the replay rule) |
| A15 | 1 (H_B) | 0 |
| W2 | 6 (3 × 2 sides) | 0 |
| V1–V20 | 20 | 6 (V9, V10, V13, V14, V16, V20) |
| R1–R3 | 3 | 2 |
| S1–S3 | 3 | 3 |
| P1–P6 | 6 | 6 |
| N1–N3 | 3 | 0 |
| B1–B10 | 10 | 2 |

---

## 6. Failures and limitations

### 6.1 Negative scientific results

| What failed | Evidence | Cause | Verified? |
|---|---|---|---|
| Adversarial training does not improve transfer (v1 C3/H2, v2 R2, A15 H_B) | §5.1, §5.3, §5.9 | the adversary acts as risk aversion (urgency); a well-chosen AC urgency reaches the same tail more cheaply | verified empirically (clones, κT_eff, direction control) and explained by Proposition 1 in the AC model; for BRACE's parametric penalised adversary the link is a first-order heuristic |
| No learned method below the AC frontier (audit, C2, X1, W2, V7) | §5.5, §5.6, §5.10, §5.11 | tail gains are movements along the frontier | verified (clone shares 96–140%) |
| Positive results reverse under a deeper book (C1, H_A) | §5.8, V1–V3 | the registered rule fills overflow at one optimistic price, which rewards fast policies that send large market orders (52% of BRACE + SNES's market orders overflow vs 37% for TWAP) | mechanism verified by re-pricing; how far the extrapolated depth overstates impact for routed orders is not known |
| The constrained adversary was never "harmful yet plausible" (v1) | E3, FU4 | the likelihood constraint does not bind; knowledge constraints remove the harm | verified within the tested grid |
| Simulator-trained corrections fail on recorded flow (V18, V19) | §5.13 | simulators over-fill limit orders and misrank means | the over-fill is verified (0.52 vs 0.08); that it explains V18/V19 is a hypothesis |
| The overlay does not transfer to Nasdaq, NQ-HO40, CHI-X, crypto (N1–N3, B5–B10) | §5.14, §5.15 | **unknown.** Hypotheses: the correction learns IEX-specific book dynamics (thin displayed depth, IEX's speed bump and order types); the beyond-book share does not explain it (13% NQ vs 7–8% BX/PSX) | not verified |
| On BX/PSX the overlay lowers the mean, not the tail (B2, B4) | §5.15 | unknown | not verified |
| VWAP benchmark reverses tail rankings (V4, V12) | §5.10, §5.12 | a schedule that tracks volume has little VWAP risk by construction | verified by construction |
| Large orders in short windows (1% in 3–6 min) | §5.10 | participation cap binds; policies trained on < 0.3% orders leave too much to the forced sale | verified |
| Real-book BRACE (W1c) does not reach TWAP (V15) | §5.12 | unknown; validation itself selected TWAP among schedules | not verified |
| Switching belief, κ-conditioning, N25 hybrid | §5.1, §5.2 | belief: no post-switch benefit (an underflow was fixed, criterion still missed); κ: budget met on 77% | verified as outcomes; causes not investigated further |

### 6.2 Methodological limitations

- **Replay is not a market.** No reaction to the policy, no hidden liquidity; refill measured only indirectly; no
  propagator calibration. The stress tests bound the depth and refill choices for the overlay, not the market's
  reaction.
- **Ten recorded levels are not full depth.** 40–53% of fresh-day orders still go beyond them (20–23% of TWAP's
  market orders on the IEX tasks).
- **One venue for the positive result.** The overlay's tail gain is shown only on IEX.
- **Registration.** Internal hashed plans, not public, not co-signed (A14 approved by message); A9–A12 written after
  the core results; BRACE + SNES singled out after the fact on the old sets (then tested on fresh data).
- **Tail estimation.** CVaR95 of a 4,096-order draw rests on about 200 orders; the S1 gain is concentrated in about 20
  orders per run.
- **Theory scope.** Proposition 1 covers a relative-entropy adversary in the AC model, not CVaR over adaptive
  policies; Min et al. (2022) show adaptive CVaR gains are possible even in AC.
- **Multiplicity in the benchmark.** The leaderboard is uncorrected across 544 cells; some cells fall below zero by
  chance.

### 6.3 Technical problems and their effect on results

| Issue | When | Effect | Resolution |
|---|---|---|---|
| κ budget file missing in the fresh-day root; silent fallback to κ = 6 | found 28 Nov | all first fresh-day evaluations of learned policies at κ = 6 | rerun at κ_ref; disclosed; no conclusion changed (§5.6). Direction-control arms were trained with the default range [2, 10] |
| `code_version()` hashed an empty folder | v2–A12 | every v2/A11/A12 run record stores `src-e3b0c44298` (sha256 of nothing) | fixed in `425a574`; code-as-run reconstructed as `8d5eac7` |
| `ppo_dr` and `ppo_mv` are one deterministic policy | found 27 Nov | identical per-order costs across all 5 seeds and both methods; `ppo_dr@qrr` seeds 0–2 near-identical | reported; effectively one seed |
| Replay overflow at one level-4 price (registered rule) | found 27 Nov | caps cost of large market orders | became the depth-sensitivity analysis |
| Exploitation-detection AUROC partly structural | v1 | label and signal share the training-simulator cost term | reported |
| Simulator evaluation not reproducible across GPU/software (cluster torch 2.1 vs DGX torch 2.7) | 28 Nov | TWAP differs by 1.3–6.2 hs | all simulator results produced on the original DGX environment |
| Training not bit-reproducible | throughout | a retrained seed differs by 0.3–3.6 hs on simulator sets | reported; inference at the seed level |
| Memory-mapped writes to GlusterFS lost pages | v6, 21–22 Dec | 4 crypto books with wrong rows; read-back then found 4 more (1 PSX, 1 fresh-day IEX book behind §7 results, 2 Nasdaq) | all rebuilt; rebuilt windows bitwise identical to those used, so every run stands (amendments 3–4) |
| AVX-only CPUs in the pool | found 24–25 Dec | 925 benchmark runs with float32 order-size differences (clone up to 2.34 hs/order) | set aside and rerun (amendments 6–7); scan fixed after it missed 35 buy-side runs |
| GPU replays of adaptive policies differ from CPU | 22–23 Dec | up to 20 hs on GTX 1080 Ti | GPUs dropped (amendment 5) |
| A GlusterFS brick down | 24–25 Dec | some file names cannot be created; failed writes truncated files to 0 bytes (paper PDF, a section file, a table) | second results store on NFS (`/users/home/s24124/ub_fallback/BENCH`), readers look in both; all writes via temp file + rename; files restored from backups |
| LNAC CPU-model dependence | 25 Dec | means up to 0.86 hs apart across CPU models | two runs replaced; LNAC above the frontier on every equity task either way |
| First policy on a new simulator drew different random numbers (N25) | 13 Nov | common random numbers held only for later policies | v2 added a warm-up evaluation |
| A11 incident: hybrids loaded base policies from the wrong root | 20 Nov | 152 of 266 policies | fixed before any DGX evaluation; affected outputs superseded and rerun |
| Done-marker path mismatch on the DGX | 13 Nov | ≈ 19 B200-hours lost | fixed |
| IEX access ended | 17 Nov | no further fresh IEX days | not circumvented |

### 6.4 Unresolved problems

1. Why the overlay transfers to BX and PSX (as a lower mean) but not to Nasdaq itself, NQ-HO40, CHI-X or crypto.
2. Whether the overlay's gain survives a replay with full order-by-order depth (no extrapolation) and with a market
   that reacts to the policy.
3. How much of H_A comes from SNES's searched weights versus its re-estimation of ν.
4. Whether a non-AC deterministic schedule (as the MOPO clones suggest) beats the AC frontier on held-out data.
5. Why training BRACE on the real book (W1c) lowers its tail but not to TWAP's.

---

## 7. Successful findings

### 7.1 What worked best: TWAP + SNES (the overlay)

- **What it is.** BRACE's bounded evolutionary correction (SNES, population 32, 200,000 orders) applied to TWAP, trained
  in the replay of IEX's recorded ten-level book on 99 days and selected on 17 validation days, ten seeds; θ = 0 (plain
  TWAP) is always a candidate, and 3 seeds kept it.
- **What it does.** It does not change the pace (mean inventory path within 0.2% of TWAP's). On 1–6% of orders it
  posts limit orders instead of market orders, chosen from the book state, which an urgency schedule cannot express.
- **Evidence.** Below the AC frontier on the 97 days of 2025 (S1, plan fixed before the books were built), below TWAP
  and its clones (S2, S3), on the fresh days (V20, R1, R2; post hoc D −0.094), under flat depth pricing, slow refill
  and buying (P1–P6), on 29 of 29 setting–draw pairs, and on BX and PSX (B1, B3).
- **Why it likely works (interpretation, not tested causally).** Fixed limit-order rules lose heavily under a deep book
  (Table 10 of the paper), so the gain must lie in *when* to post: the correction learns from the recorded book of
  the market it trades in. The same correction trained in a simulator fails (V18, V19).
- **Limits.** Small effect on the fresh days (33.41 vs 33.74); gain concentrated in the worst orders, many of which go
  beyond the recorded levels; not the lowest tail everywhere (R3; flat pricing); tail below TWAP's only on IEX; not
  seen on NQ, NQ-HO40, CHIX, CRYPTO.
- **Reproducible?** Evaluation yes (exact on the CPU type of the stored runs; within float32 across AVX2/AVX-512);
  training is not bit-reproducible, and only one training run per seed exists.

### 7.2 Other confirmed gains (conditional)

| Finding | Test | Condition |
|---|---|---|
| BRACE architecture's tail below TWAP's on fresh days | C1 | registered replay only; reverses under a deep book and on the real book |
| BRACE + SNES's tail below its speed-matched clone | H_A | registered replay; four draws; not seen under the deep book (post hoc) |
| BRACE + SNES below an equally trained BRACE | V14 | registered replay; not on the real book (46.31) |
| Adversary lowers the tail at 15 minutes, at a higher mean | V9, V10 | 2025 days; not at 3/6 minutes |
| Adversarial policy far more robust to its own adversary family | V13 | in the training simulator; a 20-step search, not a certified bound |
| Training on the real book lowers BRACE's tail there | V16 | not to TWAP's (V15) |

### 7.3 Methodological contributions that held up

1. **Frontier regret D** against market-order and continuous AC (and TWAP + 14 AC schedules in the benchmark).
2. **Speed-matched clones** for every learned policy.
3. **Two-way (days × seeds) bootstrap**; day-clustered intervals.
4. **Depth sensitivity** with the share of orders beyond the visible book.
5. **Confirmation on data unread when the plan was fixed**, with Holm and White's reality check.
6. **Several venues** (UrgencyBench), because a gain learned on one book need not carry over.
7. **Proposition 1** (relative-entropy robustness = AC urgency), with a numerical check.
8. **UrgencyBench v1**: tasks, baselines, metrics, gates, scorer, leaderboard of 68 methods (`brace_v3/bench`).

### 7.4 Robustness and reproducibility of the main results

| Result | Seeds | Draws / days | Depth rule | Venue | Reproduction of stored runs |
|---|---|---|---|---|---|
| C1 | 10 | 1 draw / 107 days | registered only | IEX | ≤ 2.3e-5 hs |
| H_A | 5 | 4 draws / 107 days | registered only | IEX | same |
| S1–S3, P1–P6 | 10 (7 corrected) | 3 draws / 97 days (+4 fresh draws descriptive) | extrapolated, flat, thick, thin; h 0–∞; buy | IEX | exact on the same CPU type |
| B1, B3 | 10 | 3 draws / 9 days each | extrapolated, h = 0 (stress descriptive) | BX, PSX | exact / float32 |

---
## 8. Alternative approaches to investigate

None of these has been run. Each is marked with what it would settle and what it would need. Any confirmatory use
needs a plan hashed before the data are read (Section 9.3).

### 8.1 Cheap, using existing runs or checkpoints

| ID | Idea | What it settles | Needs |
|---|---|---|---|
| A1 | **Ablate SNES in BRACE + SNES:** evaluate (i) the BRACE policy with SNES's re-tracked ν and W = 0, (ii) SNES's W with PPO's ν | whether H_A comes from the searched correction or from the risk-level recalibration (two of five seeds have W = 0 and still show the gain, Section 3.2) | evaluation only; checkpoints in `BRACE_N25_P2/checkpoints/policies/` |
| A2 | **Distil the overlay's decision rule.** Log the overlay's decisions (which orders switch market → limit) and fit an interpretable classifier (e.g. depth, imbalance, spread, time left, cost so far) | whether a simple rule reproduces the gain; makes the result explainable to a desk; gives a cheaper policy to test elsewhere | episode files of S1–S3 (`out/V4C`) and the overlay checkpoints |
| A3 | **Schedules beyond the AC family.** MOPO's speed-matched clones beat the AC frontier on 5 tasks (D −0.41 to −0.06) although MOPO itself does not. Search deterministic inventory paths (piecewise linear or spline, a few parameters) for CVaR on training days, then test on held-out days | whether the AC frontier is the right benchmark, and whether a non-AC shape is a simple, robust improvement | CPU only; the clone machinery exists (`ub_eval.py` clone mode) |
| A4 | **Per-cell power analysis.** Use the observed D and its bootstrap spread to compute how many days are needed to detect D = −0.1 at 80% power per task | whether B5–B10 failed for lack of power (NQ-HO40 has 8 days, crypto 6) or because there is no effect | existing bootstrap code |

### 8.2 Moderate cost

| ID | Idea | What it settles | Needs |
|---|---|---|---|
| B1 | **Train the overlay per venue.** Train TWAP + SNES on the recorded books of Nasdaq (and BX/PSX, CHI-X, crypto) training days, select on validation days, test on held-out days of the same venue | whether the gain is "learned locally, works locally" (the current reading) or IEX-specific | ten-level books for training days per venue; ≈ the W1c/v4 training budget per venue |
| B2 | **Overlay on other bases trained on recorded books:** MMM and AC κT = 1–3 as bases, trained in the real-book replay (the MMM overlay was only trained in the simulator, which failed) | whether learning a correction helps urgent schedules too, when trained on real data | as B1 |
| B3 | **Full-depth books.** ITCH and IEX DEEP+ are order-by-order feeds, so books with all price levels can be rebuilt instead of ten levels plus extrapolation | removes the extrapolation rule from every IEX/Nasdaq result (the S1 gain sits in orders that go beyond ten levels) | large storage and memory (the ten-level fresh-day IEX book alone had 303 million rows); build in node-local storage and copy with checksums (Section 10.7) |
| B4 | **Consolidated multi-venue book** on days where several venues are available (e.g. Nasdaq ITCH and IEX DEEP+ both exist for 8–12 Dec 2025 and the 2026 later-test days) | the thin-IEX-book caveat: routed orders see more depth | multi-venue time alignment; only a few common days |
| B5 | **Crypto as the source of new fresh data.** Bybit, OKX and Binance publish daily archives that are still updating (e.g. Bybit BTCUSDT perp 1,395 days held); IEX does not | gives genuinely new days for confirmatory tests | the policies fail on crypto (B9, B10), so crypto needs its own training (B1); hs cannot be pooled across crypto books (use bps or per-book normalisation) |
| B6 | **Long horizons.** Retrain with 15–60 minute draws (the 5-update pilot was too small) | whether the adversary effect at 15 minutes (V9, V10) grows into a useful method; whether BRACE closes the gap to MMM at 30–60 minutes | ≈ 13 h per run on CPU at 200 iterations (W1c timing) |
| B7 | **Better tail estimation.** EVT / peaks-over-threshold or larger draws for CVaR95; report CVaR90 and quantiles next to CVaR95 | the S1 gain rests on about 20 orders per run | evaluation only |

### 8.3 Larger steps

| ID | Idea | What it settles |
|---|---|---|
| C1 | **A market that reacts to the policy:** calibrated transient impact (propagator; Bouchaud et al. 2004) on top of the replay, or an interactive agent-based simulator validated against replay | the main remaining caveat of every replay result |
| C2 | **Publicly registered, co-signed replication** (e.g. OSF) on another venue and period, with power set from A4 | turns the overlay's exploratory results into confirmatory evidence |
| C3 | **Adaptive CVaR policies in the MMM family** with book features (MMM is the strongest classical baseline on the registered replay: fresh 3.50 / 15.83) | whether a principled dynamic CVaR policy plus learned features beats the frontier where the overlay does not |
| C4 | **Fill models for limit orders** calibrated to recorded queue dynamics (A12 started this; the coarse book cannot represent inside-spread or mid orders) | the overlay's mechanism is limit-order timing, which depends on fill realism |

### 8.4 What not to do

- Do not rerun or retune B1–B10 or any other fixed test to make it pass; that invalidates it. New ideas need new
  plans and, for confirmation, new data.
- Do not compare a learned policy only with TWAP or one AC schedule.
- Do not use simulator mean costs to rank methods (Section 5.3).
- Do not run benchmark evaluations on GPUs or AVX-only CPUs without the reproduction gates.

---

## 9. Roadmap

### 9.1 Decisions first (no compute)

1. **Pick the manuscript and its framing.** Options:
   - *Evaluation paper* (`final_paper`, current): "robustness acts as urgency; learning beats urgency only as a local
     correction trained on the market's own book; here is a protocol and a benchmark". This is what the evidence
     supports most directly.
   - *Insurance paper* (`brace_paper`): honest only if it states, as it does now, that classical urgency (KL-robust
     AC) gives the same insurance profile more cheaply; it would need the v4–v6 results added. As a method claim it is
     weaker than the evaluation paper.
   - A defensible way to keep the insurance idea inside the evaluation paper: "robust execution is insurance against
     bad fills; classical urgency sells the same insurance cheaper; learning adds a small, local gain on top of the
     best schedule".
2. Venue, template and length (47 pages; `final_paper/README.md` lists sections that can move to the appendix).
3. Commit the v3 worktree; deposit the registration folder publicly; co-sign future plans.
4. Data-licence statements (Nasdaq ITCH samples, IEX DEEP+, CHI-X, LOBSTER, Tardis).

### 9.2 Next experiments, in priority order

| Priority | Item | Why first | Rough cost |
|---|---|---|---|
| 1 | A1 SNES ablation | clarifies a confirmed result (H_A) the paper describes; evaluation only | hours |
| 2 | A2 distil the overlay | explains the one positive result; may give a simpler method | 1–2 days |
| 3 | A4 power per task | tells whether B5–B10 can ever be decided with the available days | hours |
| 4 | A3 non-AC schedules | follows directly from the MOPO-clone observation; CPU only | days |
| 5 | B1 per-venue overlay training (start with Nasdaq, which has 19 days, and crypto, which has many) | tests the "local" reading directly | about a week per venue on the CPU cluster |
| 6 | B3 full-depth books for one task (IEX-25) | removes the extrapolation caveat from S1 | build cost dominates |
| 7 | C2 public, co-signed replication | needed before any strong claim about the overlay | depends on new data |

### 9.3 Validation requirements for any new claim

- Plan written and SHA-256-hashed **before** the runs it governs (header time = hash time); amendments the same way;
  plans kept unedited so the digests verify.
- Test data never used for training, tuning or selection; declare overlaps (as the benchmark does for NQ, BX, PSX).
- Primary comparison: frontier regret D against TWAP and the 14 AC schedules (grid and continuous), and the
  speed-matched clone; report mean and CVaR95 levels side by side with TWAP and the best schedule.
- Day-clustered bootstrap (10,000 resamples), days resampled jointly across runs; Holm within the family.
- Depth sensitivity: flat pricing, h = 60 s, buying, and the share of orders beyond the recorded book.
- Reproduction: score on AVX2/AVX-512 CPUs; check stored runs reproduce (exact on the same CPU type, 1e-3 hs across
  types); read back every saved book; run `ub_integrity.py` and `ub_draw_scan2.py` before scoring.

---

## 10. Reproducibility

### 10.1 Key paths

| What | Path |
|---|---|
| Manuscript of record | `/wd/users/s24124/BRACE_v2/final_paper/main.pdf` (47 pp); Overleaf ZIP `/wd/users/s24124/BRACE_v2/BRACE_paper_overleaf.zip` (293 files, test-compiled) |
| Second manuscript | `/wd/users/s24124/BRACE_v2/brace_paper/main.pdf` (36 pp, 7 Dec); `brace_paper_overleaf.zip`; plain-language companion `PAPER_EXPLAINED_SIMPLE.md`; `EVIDENCE.md` |
| Result write-ups | `BRACE/REPORT.md` (v1), `BRACE_N25/report/RESULTS.md` (N25), `BRACE_v2/full_implementation/results/v2/{RESULTS,A9,A10,A11,A12}.md`, `BRACE_v2/review_A13/{RESULTS,RESULTS_A14,THEORY_A14}.md`, `brace_v3/RESULTS.md` (v3, checksummed: do not edit), `brace_v3/RESULTS_V4.md` (v4–v6), `brace_v3/FOLLOWUP_VERIFICATION.md`, `brace_v3/VERIFICATION.md` |
| Benchmark | `/wd/users/s24124/brace_v3/bench/{README.md, LEADERBOARD.md, tasks.json}`; results `brace_v3/out/UB_*.json`, runs `brace_v3/out/BENCH/<task>/<setting>/<draw>/<policy>.parquet` (+ the NFS second store `/users/home/s24124/ub_fallback/BENCH`) |
| Result JSONs used by the paper | `review_A13/out_paper/` (main study, κ_ref), `review_A13/out/` (κ = 6 originals and extension), `brace_v3/out/` (follow-up: `T*.json`, `V4*_results.json`, `V5_results.json`, `UB_results.json`) |
| Episode files | v2: `full_implementation/results/episodes/<set>/<policy>@<sim>_s<seed>.parquet`; A13–A15: `review_A13/out*/E*/`, `F*/`; follow-up: `brace_v3/out/<experiment>/` |
| Data roots | `brace_v3/roots/{fresh_v3, fresh_deep, u25_v3, u25_deep, w1c, cpu_main, nq_v5, nq_deep, ho40_*, bx_*, psx_*, chix_*, crypto_*}`; `review_A13/roots/{fresh, u25, ...}`; raw data `BRACE/data/` |
| Plans | `BRACE_v2/full_implementation/configs/v2_prereg.yaml`, `review_A13/PLAN*.md`, `brace_v3/PLAN_V*.md` (each with `.sha256`); copies in `final_paper/supplementary/registration/` |

### 10.2 Checkpoints

| Policies | Path |
|---|---|
| v2 main study (266 policies) and the behaviour prior | `BRACE_v2/full_implementation/checkpoints/{policies, prior.pt}` |
| BRACE + SNES (`ppo_snes@qr`) and other N25 part-2 policies | `BRACE_N25_P2/checkpoints/policies/` |
| TWAP + SNES overlays (10 seeds) and the TWAP base | `brace_v3/roots/w1c/checkpoints/policies/ov_twap_snes_s{0..9}.pt`, `ov_ac0.01.pt` |
| W1c real-book BRACE | `brace_v3/roots/w1c/checkpoints/policies/w1c_{ft,pr}_s*_it*.pt` |
| MMM + SNES overlays | `brace_v3/roots/cpu_main/checkpoints/policies/ov_mmm_snes_s*.pt` |
| Equal-budget BRACE, W6 prior, adversary-budget sweep | `brace_v3/roots/cpu_main/...`, `brace_v3/trained/{main, w6}` |
| A11/A12 per-dataset policies | `BRACE_A11/<ds>/checkpoints`, `BRACE_A12/<ds>_cl/checkpoints` |

### 10.3 Commands

```bash
PY=/wd/users/s24124/BRACE/.venv/bin/python

# Paper numbers, tables, figures (then build). Build in an NFS copy, not on /wd (Section 10.7).
cd /wd/users/s24124/BRACE_v2/final_paper/supplementary
$PY make_assets.py     /wd/users/s24124/BRACE_v2/review_A13/out_paper
$PY make_assets_ext.py /wd/users/s24124/BRACE_v2/review_A13/out_paper /wd/users/s24124/BRACE_v2/review_A13/out
$PY make_assets_v3.py  /wd/users/s24124/brace_v3/out
$PY make_assets_ub.py  /wd/users/s24124/brace_v3/out
$PY check_consistency.py        # must print ALL CHECKS PASSED (40 checks on 25 Dec)
# Never run make_assets.py on review_A13/out alone: it regenerates the superseded kappa = 6 numbers.
export PATH=/users/home/s24124/.TinyTeX/bin/x86_64-linux:$PATH
pdflatex main && bibtex main && pdflatex main && pdflatex main
# Overleaf ZIP: /users/home/s24124/BRACE_paper_build/make_zip.sh

# Follow-up tests (v3-v4)
cd /wd/users/s24124/brace_v3/code/scripts/v3
PYTHONPATH=/wd/users/s24124/brace_v3/code/src $PY ptests.py t14     # also g2, t5t6, t7t8, t9t10, t11, t12, t13, t15, t18
PYTHONPATH=/wd/users/s24124/brace_v3/code/src $PY levels.py NAME DIR WINDOWS

# A14 analyses
cd /wd/users/s24124/BRACE_v2/review_A13
$PY scripts/analyze_a14.py f1      # also f3, f4, s7, f3acc, f3h0; scenarios: scripts/scenarios.py

# UrgencyBench: checks, scoring, leaderboard, manifest (run on AVX2/AVX-512 nodes, via sbatch, not on n65;
# task roots come from ub_registry.py, the second results store from ub_registry.FALLBACK)
cd /wd/users/s24124/brace_v3/code/scripts/v3
$PY ub_integrity.py && $PY ub_draw_scan2.py      # both must pass before scoring
$PY ub_score.py && $PY ub_leaderboard.py && $PY ub_manifest.py
# Final results file: /users/home/s24124/ub_fallback/results/finalize.py (applies amendment 7 and the LNAC replacement)

# Scoring a new policy (bench/README.md section 6)
export UB_POLICY=py:mypkg.agents:make
for draw in rp_bx rp_bxb rp_bxc; do
  BRACE_ROOT=$($PY -c "from ub_registry import TASKS; print(TASKS['BX']['root'])") \
    $PY ub_eval.py BX a14 $draw 0 1 custom
done
$PY ub_scorecard.py $UB_POLICY

# Older studies
cd /wd/users/s24124/BRACE && $PY scripts/make_report.py && $PY scripts/build_report_md.py          # v1
cd /wd/users/s24124/BRACE && $PY scripts/n25_report.py /wd/users/s24124/BRACE_N25 /wd/users/s24124/BRACE_N25_P2D   # N25, parts 1 + 2 with stage D
```

SLURM: CPU jobs on `-p lowpr,week`, excluding GPU nodes and the AVX-only nodes n101–n112 (allowed-node lists used for
the benchmark are in `/users/home/s24124/ub_fallback/runs/helpers/exclude*.txt`). Memory is not tracked by SLURM here:
place memory-heavy builds on big-memory nodes by hand (the U25 windows had to be built on n166; other nodes ran out of
memory).

### 10.4 Seeds

| What | Seed |
|---|---|
| Stock roles (v2) | 20261118 |
| U25 windows `rp_u25` | 2971 (benchmark draws b, c: 52971, 52972) |
| Fresh-day draws `rp_fresh2–4` | 2914, 2915, 2916 (the seed of `rp_fresh` is in the A13 plan, not copied here) |
| Benchmark draws | NQ 61001–3, NQ-HO40 71001–3, BX 72001–3, PSX 73001–3, CHIX 74001–3, CRYPTO 75001–3 |
| Bootstrap generators | W1 20261129; W1c tests 20261207; v4 tests 20261219; v4d 20261222; benchmark 20261224 (others are stated in their plan files) |
| Training seeds | 0–4 for most learned methods; 0–9 for the BRACE policy, day-randomised PPO, the overlays, equal-budget BRACE, W1c final, and the V9/V10 adversary arms |

### 10.5 Plans and digests (sha256 prefix, IST)

| Plan | Digest, time |
|---|---|
| v1 `BRACE/configs/prereg.yaml`; follow-up `configs/followup_prereg.yaml` | in the v1 tree |
| N25 `BRACE_N25/configs/n25_prereg.yaml` (+4 amendments), `n25_search.yaml` (stage D: `logs/stage_d_prereg.sha256`) | in the N25 tree |
| v2 `configs/v2_prereg.yaml` (18 Nov), amendments A9–A12 | `logs/prereg_A9..A12.sha256`; final 7a2023fc (21 Nov 06:34:19) |
| A13 `review_A13/PLAN.md` | 1a2ca476 (27 Nov 20:37:36) |
| A14 `PLAN_A14.md`, amend1, amend2 | 0ae60035 (28 Nov 12:01:25), 56f21449 (12:07:20), 1af2a0a8 (12:29:32) |
| A15 `PLAN_A15.md` | 5d7eb953 (28 Nov 17:50:02) |
| X1, X2, X1_SIDE | ce07fac3 (28 Nov 21:03:12), 888b0f94 (21:51:21), add435a0 (29 Nov 07:28:21) |
| W1; W2, amend1, amend2 | 04c86c8c; b6024ce9 (29 Nov 08:05), 9dc3046d (08:33), d8b32fdd (08:40) |
| v3 `PLAN_V3.md` + amend1, phase2, amend2–5 | ce4ad111 (2 Dec 12:32:35); 40f05975, 4a25a747, 88548135, f97d115d, df042083, c32a9be5 (3 Dec 02:50:25) |
| W1c + 2 amendments | dd758928 (3 Dec 16:54:30); 48bb5947, a356e8f1 |
| v4 overlay | 7e681aa0 (19 Dec 13:26:25) |
| v4b robustness | cbcb5a0d (20 Dec 22:39:40) |
| v4c new days | 306d9932 (21 Dec 00:48:10) |
| v4d stress + 2 amendments | cce2b4d7 (21 Dec 06:31:10); 80c49f95, ed198b7b |
| v5 Nasdaq | 840f9d8f (21 Dec 15:03:53) |
| v6 benchmark + 7 amendments | 05e9e579 (21 Dec 16:15:50); 98bfe592, 9dfdd5bd, 06488050, b22f507f, 39c2b8b1 (22 Dec 06:13:33), 508fc2d7 (25 Dec 00:23:40), 9e005bab (25 Dec 17:49:46; master copy on NFS at `/users/home/s24124/ub_fallback/PLAN_V6_amend7.md`) |

`final_paper/supplementary/check_consistency.py` verifies the paper-relevant digests.

### 10.6 Logs

- v1: `BRACE/logs/`, `BRACE/AUDIT.md`; N25: `BRACE_N25/logs/`, `BRACE/logs/keepalive.log`.
- v2: `full_implementation/logs/`, `docs/PROGRESS.md` (run diary with incidents).
- A13–W2: `review_A13/logs/` (e.g. `logs/W2/STATUS.txt`).
- v3–v6: `brace_v3/logs/` (`jobs_*.txt`, `w1c_jobs.txt`, `v4/jobs.txt`, `v6/jobs.txt` with every milestone and
  correction), supervisor logs in `/users/home/s24124/ub_fallback/supervise/`.

### 10.7 Operational lessons (these cost time)

1. **Never run long jobs on n65.** A reaper kills compute processes older than about 30 minutes. Use sbatch, or
   detached light supervisors (`setsid nohup`).
2. **/wd (GlusterFS) during a brick failure:** some file names cannot be created (ENOTCONN), and a failed write can
   truncate an existing file to 0 bytes. Write through a temporary name + `os.replace`, verify by checksum, keep
   backups, and build LaTeX in an NFS copy (`/users/home/s24124/BRACE_paper_build/final_paper`). Memory-mapped writes
   to /wd lost pages: build large books in `/dev/shm` and copy with a checksum, then read back from another node.
3. **CPU class matters for float32 replays.** Exclude AVX-only nodes; fingerprint every run (`ub_draw_scan2.py`).
4. **GPU and software versions change simulator results.** Evaluate simulators only on the environment that produced
   the stored episodes (DGX, torch 2.7.1); replay on CPUs.
5. **Silent defaults are dangerous.** The κ fallback to 6 went unnoticed for a day; check that every root has
   `results/prior/kappa_range.json`.
6. **SLURM quirks:** transient `slurm_load_jobs error` makes `squeue` return empty (check its exit status); the
   controller occasionally stops launching jobs ("I/O error writing script"); `--export=ALL,X=1,1,1` splits at commas;
   `--mem` is rejected on `lowpr`; stale claim files from killed runners block job lists.
7. **YAML 1.1 reads `ON`, `YES`, `NO`, `OFF` as booleans:** quote tickers.
8. **Data downloads:** at most ~8 parallel streams into /wd; Tardis free tier limits; never HEAD Tardis URLs (a 302
   may count as a download); IEX access is closed (do not work around it).

---

## 11. Information that is not available

- Total compute for v2, A11 and A12 (GPU-hours) was not summed; per-run times are in the run registries.
- The seed of the first fresh-day draw `rp_fresh` and several bootstrap seeds are only in their plan files.
- v2, A11 and A12 run records do not carry a usable code hash (`src-e3b0c44298`); the code as run is the reconstructed
  snapshot `8d5eac7`.
- Co-author sign-off exists only for A14 (by message); no plan was publicly registered.
- The reason the overlay transfers to BX/PSX but not to Nasdaq, NQ-HO40, CHI-X or crypto is not known (Section 6.4).
- How much the extrapolation rule beyond ten levels overstates or understates true costs is not known; only bounds
  from the flat/thick/thin settings exist.
- The SNES ablation (A1) has not been run, so the share of H_A due to ν re-tracking is unknown.
- Data-licence terms for redistribution have not been confirmed.
- Whether a CARE 2026 template or page limit exists was not found (28 Nov).
- An earlier co-author document ("BRACE: complete research documentation and technical breakdown (for co-author
  review)", 27 Nov 2026, a Claude doc with a 15-issue review table) predates everything from A13 onwards; this file
  supersedes it.

---

## 12. Glossary of names

| Name in papers | Code / file name | Meaning |
|---|---|---|
| BRACE policy | `stack`, `stack@qr` | BRACE architecture (prior, residual, CVaR Lagrangian) trained by PPO on QR, no adversary. In v2 reports it is also labelled "PPO". Old label "plain BRACE" (do not use). |
| brace, BRACE (adversary), adversarial BRACE | `brace`, `brace@qrr` | trained on QR-R with the constrained adversary |
| twin | `stack@qrr` | same training on QR-R without the adversary |
| BRACE + SNES | `ppo_snes@qr` | BRACE policy + SNES correction |
| TWAP + SNES, the overlay | `ov_twap_snes` (X-B) | SNES correction on TWAP trained on the recorded ten-level IEX book |
| MMM + SNES | `ov_mmm_snes` (X-A) | SNES correction on MMM trained in the QR simulator |
| real-book BRACE | W1c, `w1c_ft` | BRACE policy fine-tuned by PPO in the replay of the real ten-level book |
| equal-budget BRACE | `eqb`, L9 | BRACE policy trained for 215 PPO iterations |
| CVaR-optimal prior | W6 | prior refitted with AC κT = 3, 6 and MMM experts |
| KL-robust AC | `a9_kl` | AC with κT = 4 (ambiguity-averse AC) |
| calibrated AC | `ac_cal` | AC with urgency chosen on the training simulator |
| MMM | `mmm` | CVaR-optimal dynamic policy of Min, Moallemi and Maglaras (2022), κT = 3 |
| QR, QR-R | `qr`, `qrr` | queue-reactive simulator; with the bounded neural residual |
| registered rule | — | 3-level replay with overflow at one price (in `final_paper`, "registered rule" means this) |
| extrapolation rule | — | deep-book pricing beyond the visible/recorded levels at the mean level size (`\cref{sec:depth}` in the paper) |
| fresh days | `rp_fresh*` | 107 IEX days, 15 Jun–13 Nov 2026 |
| U25, "days of 2025" | `rp_u25*` | 97 IEX days, Jan–Oct 2025 |
| C1, C2, H_A, H_B | A13/A14/A15 | the confirmatory tests |
| T1–T4 | paper §4.3 | mechanism predictions (urgency, speed, no free lunch, direction) |
| V1–V20 | paper §7 | follow-up tests; **the plan files call them T1–T20** (renamed to avoid a clash with T1–T4) |
| W1 (two meanings) | `review_A13/PLAN_W1.md` vs `brace_v3` work package W1 | the post hoc insurance profile (29 Nov) vs the real ten-level-book work package (v3) |
| R, S, P, N, B tests | v4b, v4c, v4d, v5, v6 | overlay robustness, new days, stress, Nasdaq, benchmark |
| Tier A / Tier B | UrgencyBench | 22 methods with clones / 46 further methods without clones |
