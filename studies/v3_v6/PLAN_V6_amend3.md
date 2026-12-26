# PLAN v6, amendment 3: G1 read-back of saved deep books; CRYPTO mirror gate tolerance (before any CRYPTO evaluation)

Written 21 Dec 2026, after PLAN_V6_benchmark.md (05e9e579), amendment 1 (98bfe592) and amendment 2 (9dfdd5bd), and before
any CRYPTO evaluation output exists (three CRYPTO packs that had started were cancelled while loading data, with no output;
all CRYPTO packs are held until the gates below pass).

## What is found

- The buy-mirror gate (G-mirror) failed on all three CRYPTO draws (job 191851): deep levels 1-3 against the registered
  windows differed by up to 38.6 (queue in units of the average event size) where 0 was required.
- A diagnostic on draw rp_cr (ub_diag_mirror.py, job 191880) and a read-back of the saved deep files (job 191883) showed
  two separate things:
  1. Four saved crypto deep files differ from the registered book on a few rows: BF-ETH 31, BF-SOL 776, BN-SOL 125,
     DB-ETH 301 rows (of 6-59 million test rows), mostly stored zeros where the registered queue is positive. All four
     were written on n148 (64 GB) by the job in which three other processes were killed for lack of memory. G1 compared
     the rows in memory before they were written through a disk-backed memmap and saved, so it could not see this. The
     other four files (BF-BTC, BN-BTC, BN-ETH, DB-BTC) are exact.
  2. Apart from those rows, deep levels 1-3 and the registered windows differ only by float32 rounding (relative
     difference at most 1.2e-7, absolute at most 1.2e-4): crypto sizes are fractional, and float32(float32(x) / a) and
     float32(x / a) can differ in the last bit. Equity sizes are whole numbers below 2^24, stored exactly, so the equity
     gates are exact.
- Rows whose stored deep book is all zero also occur in the four exact files (BF-BTC 1.5%, BN-BTC 8.9%, BN-ETH 0.15%,
  DB-BTC 1.6% of test rows); there the registered levels 1-3 are zero too (an empty book in the registered data), so they
  are not a build error. They are part of the study's registered crypto events and are left as they are.

## Change

- G1 gains a read-back: after saving, the saved deep file is read back row by row and its bid/ask levels 1-3 (dq and
  dqp) must equal float32 of the registered queues on every row the task replays (every row for the equity venues; test
  rows for CRYPTO), difference 0 (ub_readback.py; for CRYPTO also inside ub_crypto.py deep, before the file is moved in
  place). This is applied to every deep book the benchmark uses: the five new venues and the IEX-25, IEX-26 and NQ books
  behind the stored runs. A file that fails is rebuilt on a large-memory node and read back again; every later file
  derived from it (deep windows, buy mirrors) is rebuilt, and every evaluation that used it is rerun.
- The four failing crypto files are rebuilt on n174 (754 GB); deep windows and buy mirrors of all three CRYPTO draws are
  rebuilt from the read-back-checked files. The mirrored deep files written from the failing files are deleted; the
  failing files are kept (deep_<asset>.bad.npz) until the rebuild passes.
- G-mirror for CRYPTO only: deep levels 1-3 against the registered windows (sell and buy) must agree to a relative
  difference of at most 1e-6, in place of an absolute 1e-6; a positive registered queue stored as zero still fails. The
  equity gates stay exact. The simulator takes levels 1-3 from the registered windows and only levels 4-10 from the deep
  book, so this rounding does not enter any run.
- Everything else (tasks, draws, seeds, tiers, metrics, tests B1-B10, Holm correction, readings fixed in advance) is
  unchanged.
