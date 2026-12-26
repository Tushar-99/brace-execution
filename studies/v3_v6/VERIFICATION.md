# BRACE completion and verification

7 December 2026, India Standard Time

The planned v3 research evaluation is complete. W1c reduced recorded ten-level execution cost relative to v2 BRACE. TWAP remained cheaper on both the mean and the tail. The results apply to a replay in which recorded order flow does not respond to the policy. The project has no demonstrated live-execution performance.

| Fresh ten-level replay, immediate refill | Mean cost, half-spreads | CVaR95, half-spreads |
|---|---:|---:|
| TWAP | 5.65 | 33.74 |
| Deep-book-trained BRACE | 6.66 | 40.88 |
| Original BRACE | 8.51 | 44.25 |

The experiment used 4,096 episodes from 107 trading days. Training and selection used separate days. T16 was supported. Its day-clustered 95% interval for retrained minus original BRACE was [−5.05, −1.78] half-spreads. T15 was unsupported, and its comparison with TWAP also answers T17. The report counts the duplicate in the three-hypothesis Holm family. [Full research results](RESULTS.md) · [Machine-readable tests](out/T15T17.json) · [All comparison levels and intervals](out/W1c/deep_comparison.csv)

## Recovery and implementation

The original project aimed to train a risk-constrained execution policy against plausible adversarial order flow and measure transfer across simulated and recorded markets. The original study, follow-ups and Nasdaq experiments preceded v2, the independent A13–A15 reviews, and v3. The active v3 worktree contained substantial uncommitted changes before recovery. The local Git branch `brace-v3-verified-20261207` preserves those changes in `d013c18` and the implementation in `6cc7902`. The verified tip is `e90b274`, which also stops the data and development launchers immediately on a rejected scheduler submission. Both rejection paths passed a simulated Slurm failure check. The original v2 branch and v3 working index were preserved.

- Resumed 20 interrupted PPO jobs from optimizer checkpoints and reconnected six validation jobs with failed dependencies. All 20 histories contain 200 consecutive updates. All 160 scheduled snapshots exist. All 55 development-policy and schedule outputs passed selection checks. [Training curves](out/W1c/training_curves.csv) · [Validation candidates](out/W1c/validation_table.csv)
- Froze the fine-tuned policy at iteration 150 before fresh-day testing. Ran all ten selected seeds under five replay conditions, producing 50 final episode tables. The launcher now groups work by replay condition, serializes retries for the same condition, and schedules the final analysis after the full array succeeds. [Frozen selection](out/W1c/selection.json) · [Depth counts](out/W1c/depth_counts.csv)
- Implemented an optional compiled CPU replay. The parity test compared every rollout tensor and every updated policy weight over two real PPO iterations. The two runs agreed byte for byte. End-to-end times were 314.1 s for eager replay and 19.0 s for the compiled path. The second run benefited from a warmer storage cache. All 20 confirmatory training jobs used the original CPU implementation.
- Fixed interrupted snapshot publication, repeated invocation of completed training runs, the handling of empty depth tapes, and memory mapping of invalid, object and compressed NPZ members. Evaluation distinguishes stored and compressed tapes and publishes market-order counts before marking each episode table complete. Validation checks episode pairing, policy identity, sample size, risk budget, horizons and costs. One adjacent float32 value is allowed for parent order size because CPU implementations of the exponential rounded a small number of otherwise identical draws differently.
- Implemented a batched whole-day bootstrap that runs on CPU or CUDA. The archived explicit-resampling CPU implementation and the medium B200 MIG profile independently reproduced both fresh-day contrasts. The T16 empirical one-sided bootstrap fraction was 0/10,000. The full, medium and small B200 profiles also reproduced the archived T14 interval.
- Repaired visible-order pricing in a separately identified, post-hoc simulator mode. All eleven G2 comparisons passed the original tolerance of 0.0001 half-spreads. The maximum shallow-episode discrepancy was 0.00000382. The historical G2 failure is retained with the original results. [Numerical audit](out/G2_audit/visible_pricing.json)
- Corrected the crypto venue in both manuscript packages after tracing feed code BF to Binance USD-M futures. The corrected texts disclose the original X1 plan’s naming error. Rebuilt both PDFs and Overleaf archives with the original registration files. Updated the v3 deck, its source checks, notes and speaker PDF with the held-out W1c result. [Presentation](presentation_deck/presentation/slides.pdf) · [Speaker script](presentation_deck/speaker_script/speaker_script.pdf)

## Verification and compute

| Check or allocation | Result |
|---|---|
| Final source suite, CPU and GTX 1080 Ti | 18 passed, including optional compiled replay, the original parser fixture, statistical equivalence and interrupted policy writes |
| Training recovery | 20 completed jobs, 80 requested CPU cores across the jobs, 509.16 allocated CPU-core-hours in aggregate |
| W1c final replay | Five successful four-core Slurm tasks, 196–289 seconds each |
| DGX B200 | Successful scheduler allocations on full B200, 1g.45gb MIG and 3g.90gb MIG using PyTorch 2.7.1+cu128. Five successful verification allocations totaled 36 GPU-allocation seconds. Queue saturation prevented some repeat allocations. The DGX home quota required temporary job-local storage |
| Final W1c GPU cross-check | Medium MIG reproduced T15 and T16 using 10,000 resamples, about 0.11 s for the computation and output comparison and 116,725,248 bytes peak Torch allocation |
| Historical outputs and plans | X1 892/892, X2 160/160, corrected-kappa K18 183/183, all ten v3 plan digests matched |
| Publication checks | Both manuscript consistency checks passed. The v3 slide build passed 88 source checks and 11 PDF checks, with 17 slides, 28 references and a clean standalone ZIP rebuild |

Allocated CPU-core-hours reflect scheduler reservations. GPU statistics describe the verification workloads. The largest part of the recovery was the CPU training specified in the research plan. The [implementation guide](code/README.md) gives the test and final-analysis entry points. The [verification manifest](provenance/verification_20261207.sha256) identifies the delivered result and publication files.

## Scope and outstanding dependencies

- The review covered the accessible Claude Code records, project memories and file-history revisions, local Git history and worktrees, study plans, source, documents, job logs and result manifests. Twelve JSONL archives contained 60,581 parseable records. Two malformed records could not be decoded. A static pass parsed 226 distinct Python sources in the inspected project trees. The original BRACE checkout had no commits, and early training records have incomplete historical source hashes. Earlier completed phases were checked against preserved artifacts and audits. Only W1c and the specified verification workloads were executed again.
- The download cutoff in the project manifest is 26 November 2026. IEX has 474 of 514 expected dates on disk, 20 source gaps and 20 outstanding downloads. Anonymous requests for a missing date and a previously available control date both returned HTTP 401. Completing those downloads requires authorized provider access. The 107-day W1c test set was complete.
- Historical modeling limitations include the approximate fill and impact rules, the KNN event cap, variation across training environments, and data-dependent tail performance. A calibrated reactive ten-level market, long-horizon retraining and prospective or paper-trading validation remain separate studies. A live venue integration and its risk controls have not been validated.
- Corresponding-author details, affiliations, funding and disclosures, venue choice, data redistribution rights and any external deposit or submission require author or provider decisions. The two manuscripts share results. Their README files identify the submission steps.
