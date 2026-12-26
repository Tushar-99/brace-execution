# BRACE follow-up verification

8 December 2026, India Standard Time

BRACE now has a reproducible historical execution benchmark, seven more days of reconstructed order books, and a tested pacing rule. On those seven days, pacing increased BRACE's simulated parent-order completion from 42.59% to 96.85%. Paced TWAP completed 97.99%. The cost comparisons and the longer-horizon pilot give no basis for promoting BRACE over TWAP for live execution.

The original goal was to train a risk-constrained execution policy against simulated adverse order flow and test its transfer to recorded markets. The earlier review covered the accessible Claude Code archives (60,581 parseable records in 12 files, plus two malformed records), project memories, file-history revisions, Git worktrees and commits, research plans, sources and run outputs. The registered 107-day study is complete. Deep-book retraining reduced mean cost from 8.51 to 6.66 half-spreads and worst-5% mean cost from 44.25 to 40.88. TWAP achieved 5.65 and 33.74. The experiments below use separate outputs and carry exploratory status. [Original results](RESULTS.md) · [Earlier verification and scope](VERIFICATION.md)

## Capture recovery

The inventory now probes each outstanding IEX date individually and distinguishes exchange closures, confirmed missing objects and refused access. A held control date returned HTTP 401 while seven outstanding dates returned 200. Those seven captures covered 17–20 and 23–25 November 2026 and totaled 123,666,845,757 bytes. Each download was pinned to the provider's object generation, checked against the provider's size and MD5, and independently checked during streaming. Interrupted transfers can resume. Checksum failures retain the mismatched bytes for diagnosis. The watchdog schedules reconstruction for verified captures.

Seven Slurm jobs filtered the captures with zero reported sequence gaps. For each date they reconstructed ten levels of depth for all 34 configured symbols. Checks covered ZIP CRCs, nonempty finite nondecreasing timestamps and a 40-column book for every stored event time. All 238 resulting SHA-256 digests were independently rechecked. The updated C reader also rejects truncated records. It reproduced the prior binary's output byte for byte on a 25,127,036-byte extract of a recovered capture containing 159,998 packets and 211,668 feed messages. [Book checksums](out/followup_20261207/books_202611.sha256) · [Parser parity check](out/followup_20261207/parser_check.json)

At the project's 26 November cutoff, the inventory covers 481 of 493 IEX trading sessions. There were 21 full exchange closures in 514 weekdays. The other 12 sessions still returned HTTP 401 on 8 December. The missing dates fall outside the registered 107-day test. All other download series passed the configured completeness check, which allows confirmed source gaps. The restarted watchdog recorded the same result and checks for restored access hourly. [Per-date HTTP results before recovery](out/followup_20261207/iex_access.csv) · [Final inventory](out/followup_20261207/downloads_final.json)

## Paired order execution

The refill calibration compared large market sells with time-of-day-matched controls on 16 stocks. The fit used 82,848 pairs across 320 training stock-days. Evaluation used 69,508 pairs across 272 validation stock-days. Stock-averaged validation mean squared error was 2.2051 for the fitted model, 2.6487 for immediate refill and 2.2001 for persistent depletion. Nine stocks selected persistent depletion. This estimates a response from historical events. The background feed in replay still follows its recorded path. [Per-stock fit and validation errors](out/followup_20261207/refill/fit.json)

Limits reject child orders above 20% of the parent or based on a feed older than five seconds. Pacing clips proposed size and advances market orders when the remaining decision times and participation limits would otherwise leave insufficient capacity. A separate midpoint halt cancels resting orders and blocks subsequent fills, including terminal cleanup. The depth walk uses shared high-precision interval boundaries to conserve the executed quantity. Inventory reconciliation and halt invariants were checked after each decision.

| Recorded cohort | Policy | Completion with limits | Completion with limits and pacing | Mean inventory left after pacing |
|---|---|---:|---:|---:|
| 107 days, 4,096 parents | BRACE, ten seeds | 18,364 / 40,960 (44.83%) | 40,024 / 40,960 (97.71%) | 0.73% |
| Same parents | TWAP | 3,996 / 4,096 (97.56%) | 4,032 / 4,096 (98.44%) | 0.38% |
| Seven recovered days, 448 parents | BRACE, ten seeds | 1,908 / 4,480 (42.59%) | 4,339 / 4,480 (96.85%) | 0.85% |
| Same parents | TWAP | 433 / 448 (96.65%) | 439 / 448 (97.99%) | 0.37% |

The BRACE denominators count ten policy runs on each distinct parent. The seven-day design fixed four intraday starts per stock and earlier-date order-size scales before reconstruction. The 107-day replay uses the archived parent orders directly. This fixed a detected cross-CPU rounding difference when regenerating quantities. All 44 scenario/policy tables passed row-by-row pairing, including exact parent-size equality. The seven later days contributed 14,784 policy/order/scenario observations and passed the separate design check. In the 107-day halt replay the mean remaining inventory was 52.78% for BRACE and 51.33% for TWAP. No order filled after the halt. [107-day results](out/followup_20261207/execution_summary.csv) · [Seven-day design](out/followup_20261207/later_days/design.txt) · [Seven-day results](out/followup_20261207/later_days_summary.csv)

| Calibrated replay with unrestricted completion | BRACE mean cost | TWAP mean cost | BRACE worst-5% mean cost | TWAP worst-5% mean cost |
|---|---:|---:|---:|---:|
| 107 days | 86.99 | 87.09 | 725.96 | 723.80 |
| Seven recovered days | 133.95 | 132.25 | 775.93 | 773.91 |

Costs are in half-spreads. BRACE results average the ten seed-level statistics. Every parent completed in these unrestricted runs. Every worst-5% order in both cohorts, for every policy, used simulated liquidity beyond the ten observed levels. The follow-up extrapolates that depth from the opening snapshot and allows volume to remain depleted. This explains why the cost scale differs from the original immediate-refill study and limits what the tail numbers say about actual fills. Constrained scenarios report completion and residuals because a partial fill does not supply the whole-parent execution cost.

## Longer horizons and compute

Three independently seeded policies each trained for five PPO updates of 256 simulated orders, totaling 3,840. The study froze each final iterate without selecting a winner. On the two existing 1,024-order W5 sets, the following worst-5% mean costs were measured in half-spreads. [Pilot design](out/followup_20261207/horizons/design.txt) · [Per-seed results and TWAP replication](out/followup_20261207/horizons_summary.csv)

| Horizon | Long-horizon pilot | Original short-trained policies, matched seeds | TWAP |
|---|---:|---:|---:|
| 30 minutes | 42.02 | 34.39 | 37.26 |
| 60 minutes | 62.74 | 52.65 | 54.02 |

The five-update pilot had a smaller training budget than the original model and reused previously analyzed test days. All three training jobs ran on DGX B200 partitions, two on 1g.45gb and one on 3g.90gb. The allocations totaled 683 seconds (11 min 23 s), one GPU partition per job. Each job reported 58,095,616 bytes of peak Torch GPU allocation. A full-B200 request encountered a busy queue. The CPU cluster supplied 47.95 allocated core-hours for successful follow-up jobs, including 40.30 for reconstruction. An earlier cancelled array and a failed smoke run used another 2.45 allocated core-hours. These are scheduler reservations. The original recovery's 509.16 training core-hours and earlier B200 checks are counted separately. [DGX accounting](logs/followup_20261207/dgx_accounting.tsv) · [CPU accounting](logs/followup_20261207/cluster_accounting.tsv)

## Source and verification

All 46 source-suite checks passed in their respective checkouts, including the CPU and CUDA simulator checks. The parser fixture uses the original 2012 INTC sample. A regression test covers adjacent float32 order sizes and mismatched asset ordering. The report verifier independently reproduced 44 execution table summaries, 18 horizon comparisons and 33 later-day summaries. [Original project, 14 tests](logs/followup_20261207/v1_latest_tests.log) · [v2, eight tests](logs/followup_20261207/v2_corrected_tests.log) · [v3, 24 tests](logs/followup_20261207/v3_latest_tests.log)

The implementation is preserved in three local branches. Each included source blob was checked against the working file. The active branches and staging indexes were preserved. [Full revisions and file lists](out/followup_20261207/source_revisions.json)

| Repository | Branch | Commit |
|---|---|---|
| Original BRACE data-pipeline sources | `brace-data-recovery-20261208` | `b1984bf6d61f` |
| v2 sample-fixture correction | `brace-v2-fixture-20261208` | `cb37c6c6f026` |
| v3 implementation | `brace-v3-followup-20261208` | `0eec46bda6d2` |

From the `brace_v3` directory, the following commands reproduce the comparison tables and verify the delivered artifacts. The book manifest uses paths relative to the original BRACE checkout. The implementation guide describes the Python environment, source suites and experiment entry points. [Implementation guide](code/README.md) · [Follow-up artifact manifest](provenance/followup_20261208.sha256)

```bash
export PYTHONPATH="$PWD/code/src:$PWD/code/scripts/v3"
/wd/users/s24124/BRACE/.venv/bin/python code/scripts/v3/followup_report.py "$PWD" "$PWD/out/followup_20261207" --later
sha256sum --quiet -c provenance/verification_20261207.sha256
sha256sum --quiet -c provenance/followup_20261208.sha256
(cd ../BRACE && sha256sum --quiet -c ../brace_v3/out/followup_20261207/books_202611.sha256)
```

## External dependencies and research limits

- **Historical data.** The 12 inaccessible sessions are 14 and 17–20 March 2025, 2, 24, 26 and 29–31 December 2025, and 16 November 2026. Obtaining those sessions requires provider access to change or an approved alternative. A ready-to-send inquiry is available for the data owner. [Access request draft](out/followup_20261207/publication/author_steps.txt) · [IEX historical market data](https://iextrading.com/trading/market-data/index.html)
- **Publication.** Both alternative v2 manuscripts have anonymous PDFs and standalone source ZIPs rebuilt with their bibliographies and figures. The build checked known author identifiers, visible text, PDF metadata and references. The authors still need to pick one manuscript and venue and confirm affiliations, disclosures and redistribution rights before external submission. [Anonymous review files](out/followup_20261207/publication) · [Author instructions](out/followup_20261207/publication/author_steps.txt)
- **Deployment.** The tested execution controls run in a synchronous historical simulator. A prospective paper-broker trial still needs a provider and paper-environment access. Venue acknowledgments, asynchronous cancellations, reconnect and restart reconciliation, and realized counterfactual fills remain unverified. A fully reactive market model and a larger long-horizon training study are also open research questions. The evidence supports historical research use. Live-trading readiness has yet to be demonstrated.
