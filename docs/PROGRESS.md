# BRACE v2 run log

Started 2026-11-18 ~12:00 IST on the user's request (full improved implementation, complete run including the
held-out test evaluation, co-authors review afterwards). Everything runs under SLURM from
/wd/users/s24124/BRACE_v2/full_implementation (BRACE_ROOT = that folder); Python = /wd/users/s24124/BRACE/.venv
(read-only use). The original folders BRACE, BRACE_N25* are never written.

## Pipeline and job ids

| Step | Script | Job(s) | Notes |
|---|---|---|---|
| Config + stock roles | scripts/v2_make_config.py | n65 (seconds) | docs/stock_roles.json, configs/base.yaml |
| Data, 20 tickers | scripts/v2_data.sbatch (array) | 152917 | AAPL was OOM-killed silently (grep hid the exit code); rerun 152984 (--exclusive on n102, 12 cores) killed again at 23 GB; rerun 153016 on n183 (64 cores; NVDA needed 62 GB there); all scripts now use pipefail |
| Calibration steps A / B | A: scripts/v2_calib_steps.sbatch; B: scripts/v2_dgx_pipeline.sh | A 153076 (cluster n69 GPU 1); B on the DGX slice job 9270 (two processes) | neural fits capped at 150k events per day; day-level epsilon bootstrap; fits exchanged by scripts/v2_sync.sh |
| Calibration assemble | scripts/v2_dgx_pipeline.sh | DGX 9270 | train / val / test / hivol / oot params, prior + kappa range, per-day tables |
| Extra markets data | scripts/v2_market_data.sbatch | iex 152940, chix 152941, crypto 153104 (n183) | crypto rebuilt after three converter fixes (see issues) |
| Extra markets calib | scripts/v2_market_calib.sbatch | 153102 (n69 GPU 1, after A) | QR tables + price-move fit; params pushed to the DGX by v2_sync.sh |
| DGX | scripts/v2_dgx_job_slice.sh -> v2_dgx_pipeline.sh (one 3g.90gb MIG slice, 12 CPUs; full B200s all taken, earliest ~2026-11-20) | 9270 | calibration B, assembly, sp, t1, t2, ev_dgx, ev_cl; scripts/v2_sync.sh on n65 every 5 min (pid in logs/sync.log) |
| Report | python -m brace.v2report.build | after ev | results/v2/{tables,figures,RESULTS.md,numbers.json} |
| Deliverables | scripts/v2_make_deliverables.sh | last | ../paper_essentials |

## Smoke test

ac_lo, ac_lo_imb (3 candidates), stack_dr (1 iteration, fake day tables) on the BRACE_N25 simulators in the
scratchpad, before the v2 runs.

## Issues met

- 2026-11-18 13:22 calibration A started before AAPL existed (AAPL task OOM-killed, reported COMPLETED): cancelled the
  chain, reran AAPL on a whole node, resubmitted calibration.
- 2026-11-18 13:35 crypto: Coinbase BTC / Binance spot BTC days with zero events or 190-tick spreads: the original
  Tardis loop ignored is_snapshot; fixed in src/brace/data/tardis_v2.py, all 12 crypto assets rebuilt.
- 2026-11-18 14:11 calibration B on n72 cancelled by root 2 s after start: n72 drained (SlurmdSpoolDir full).
- 2026-11-18 14:30 GPU capacity: n69 GPU 0 has a dead fan (0 %, 83-91 C idle, 1.5 TFLOP/s in a matmul test vs ~10
  healthy) -> never used; GP100 nodes n74-n79 and n84: the scheduler estimates starts in December (other users' CPU
  jobs hold the cores the GPUs are bound to; --gres-flags=disable-binding did not change the estimate); DGX B200s all
  taken by other users. Usable now: n69 GPU 1 and n83. Workers stay queued on n84/n74/n77 in case they free up.
- 2026-11-18 14:45 calibration bug found and fixed before any fit was used: the realised-variance target of the
  price-move fit (qr_calib.realised_pref_var) was computed over the continuous time axis in raw ticks, so the gaps
  between training days months or years apart dominated it (AMD training target 90.4 instead of 0.28 coarse ticks^2/s;
  later test 1180 instead of 0.21). Now within days, in each day's coarse ticks; realism returns also within days.
  Calibration restarted; the untouched-stock test simulator built with the old target was deleted and is rebuilt.
- 2026-11-18 15:00 the user allowed DGX use: training and most evaluation moved to one B200 (no shared file
  system: bundle out, rsync back; disjoint job lists so no run is trained twice). Queued GP100 / n84 workers cancelled.
  Evaluation through brace.exp.job is bit-identical on GTX 1080 Ti and B200 (tested 2026-11-12), so the extra-market
  sets evaluated on the cluster keep common random numbers with nothing (they are separate sets anyway).
- 2026-11-18 15:20 n83's GPU also has a dead fan (90 C, 291 MHz): calibration B there ran ~7x slower and was stopped.
  Only n69 GPU 1 is healthy on the cluster. DGX: per-job limit 12 CPUs, one job per QOS; one medium slice free.
  Hybrid set up: calibration A on n69 GPU 1, everything else on the DGX slice; v2_sync.sh exchanges files.
- 2026-11-18 15:40 crypto converter, two more fixes after checking spreads (Binance spot BTC should be ~1 tick, was
  30-200 ticks): (1) Tardis splits one exchange message into one row per level with the same timestamp; events are now
  recorded after the whole message (book states inside a message are artefacts); median spread now 1 tick (80 % of
  events); (2) Binance / Deribit publish book changes in 100-ms batches, so a decrease is matched to trades in the
  110 ms before the batch (Coinbase keeps +-5 ms). All 12 crypto assets rebuilt (153104).
- 2026-11-18 15:40 DGX slice job has 48 GB of host memory (4 GB per CPU, 12 CPUs max); one calibration process peaks
  near 38 GB, so the second parallel process was killed. Calibration B now runs as one sequential process; the
  realism / impact jobs (which read every event file) run alone after training. The pipeline file was replaced with
  mv (the running bash keeps the old copy); a watcher re-triggers READY when the first attempt pauses.
- 2026-11-18 16:00 single DGX calibration process also exceeded 48 GB (whole 20-day event files read as objects).
  load_events now filters rows at read time (split / day / time range, pyarrow) and reads kind / side as categories;
  build_tables reads only its 28 columns. NVDA training sequence peak 4.9 GB (was > 38 GB).
- 2026-11-18 16:06 the DGX slice is fast (residual_unbounded fit in 227 s vs 784 s for residual on the 1080 Ti), so
  calibration A was stopped on the cluster after its residual fit (kept: one residual for everything) and its other
  steps (boot0, mdqr, knn_abm_occ) run as a second process in the DGX job (detached srun step from the login node).
  Extra-market calibration resubmitted on n69 GPU 1 (153132).
- 2026-11-18 19:00 DGX assembly: train / test / oot / val simulators saved (16:39, 17:08, 17:40, 17:50), prior fitted
  (kappa 14.86-22.31), per-day tables 9 of 18 days done by 19:02 (about 5.5 min per day).
  Extra-market calibration moved to the DGX: cluster job 153132 asked for both n69 GPUs (to get GPU 1) and waited with an
  estimated start of 2026-11-19 05:24, because another user's jobs hold n69. Cancelled; market events (9.7 GB) copied to
  ~/brace_dgx/v2/code/markets/<m>, code/data -> run/data symlink so v2_market.py writes into run/data/processed;
  scripts/v2_dgx_market.sh runs as an overlap step of job 9270 (3 CPUs; crypto, chix, iex, untouched), log
  run/logs/dgx_market_calib.out. IEX, CHI-X and crypto had never been calibrated before this run.
  Job counts: t1 48, t2 10 (58 policies), sp 3, ev_dgx 288, ev_cl 48.
- 2026-11-18 19:07 crypto calibration on the DGX killed (exit 137, job memory limit 48 GB): the busiest crypto assets
  have up to 59 million test-split rows (BF-ETH 78 M rows in all), ~40 GB peak in build_tables. Day-table process and
  CHI-X calibration unaffected. Fix without touching shared code: scripts/v2_market.py gained modes 'tables' (build_tables
  -> markets/<m>/data/processed/tables_<m>_<split>.pt) and 'fit' (fit_theta on the GPU, same call as 'calib').
  Crypto tables on cluster CPU node n141 (127 GB free; scripts/v2_market_tables.sbatch, job 153255), then the fit on the
  DGX slice (code/scripts/v2_dgx_market_fit.sh, log run/logs/dgx_market_fit.out), started automatically by a chain on
  n65 after the CHI-X / IEX / untouched calibrations finish.
- 2026-11-18 19:20-20:05 (user: use all compute aggressively; try all approaches on standard benchmarks)
  * Two full B200s (qos_full) obtained as job 9315 (13 h 15 min limit: a 4-day request was held because the node was
    planned for other users' pending jobs at 09:07 tomorrow). scripts/v2_dgx_helper.sh (MPS, same lists, atomic claims);
    scripts/v2_dgx_full_keeper.sh on n65 resubmits full / medium runner jobs until V2_ALL_DONE; small-slice job 9316
    queued. run_jobs.py: stops claiming near the SLURM job end (4 h training / 1 h evaluation), releases stale claims of
    dead runners on the same host, waits for a list's gate marker (<list>.wait).
  * FB -> META symbol bug found by the day-table fit (ZeroDivisionError on 2025-12-09; FB on the 2025 days: ~42 USD,
    0-56 shares a day). itch.read_day reads FB as META from 2022-06-09; FB rebuilt on n141 (153265, 12.8 GB, 4.5 min;
    2025-26 days now 567-668 USD, 1.5-2.2 M shares, 12-40 events/s); scripts/v2_dgx_evalfix.sh rebuilds test / oot /
    hivol simulators and the test-day tables in job 9315, then touches V2_EVAL_READY (gate of sp, ev_dgx).
  * hivol had never been written (killed at 48 GB without a message: the pipeline's calib() pipe hides exit codes);
    _hivol_events now reads TABLE_COLS only.
  * Training started 19:45 on 9270 (5 processes) and 9315 (10) with V2_CALIB_DONE set by hand (training inputs
    complete); sp, ev_dgx gated on V2_EVAL_READY, ev_cl on V2_MARKETS_READY.
  * IEX: NVDA events had run out of memory (152940_11) -> rebuilt with the IEX tables on n143 (153266), fit on the DGX.
    Crypto tables on n141 (153255, 51.7 GB peak, 10 min), fit on the DGX after the untouched calibration.
  * Extension (prereg amendment A6): lists t3a 91, t3b 110, t3c 2, ev3 1293, ev3m 321 (brace.exp.v2 lists_ext);
    standard sets v2_nfk_* (Nevmyvaka, Feng & Kearns 2006 grid) and v2_lob12* (LOBSTER sample day, market lob12 in
    scripts/v2_market.py). Extension runner scripts/v2_dgx_ext.sh in job 9315 (2 per GPU) from 19:58.

## 2026-11-18 22:15 IST
- Core training (t1, t2) finished on the two full B200s (job 9315) at 21:02; V2_DGX_TRAIN_DONE written.
- Rebuilt evaluation simulators (amendment A4/A5): test + later-test (21:27) and high-volatility (21:58) done; per-day
  tables 2025-12-08..11 done, 12-12 and the three later-test days running (05-18 and 06-12 now in parallel through
  `scripts/v2_day_tables.py <date>`, atomic save). Evaluation gate V2_EVAL_READY opens when all are written.
- Extra markets: CHI-X, untouched, IEX (test + later-test), LOBSTER 2012 fitted; crypto fit running in 9270.
  Crypto calibration losses are high (BN-BTC 15.4, BF-BTC 8.5, CB-ETH 3.9): small-tick venues, the queue-reactive
  model cannot produce their price variance in spread units. Reporting rule A7 (flag loss > 1, summaries with and
  without flagged assets) added before any evaluation.
- 9315's own helper is an older copy that waits on the sp list; added in-job runners `scripts/v2_dgx_lists.sh`
  (fill: t3a t3b t3c ev3 ev3m, 2 per GPU; core: ev_dgx ev_cl, 3 per GPU, gated).
- 22:20 V2_MARKETS_READY (crypto fit done: losses 0.86-15.4, only CB-SOL and DB-SOL <= 1). Core market evaluations
  (ev_cl, 48 jobs) started in 9315 (runner "mkt", 2 per GPU).
- Report: new `src/brace/v2report/extension.py` (A6-A8: TX0-TX9 tables, FX1-FX5 figures; called from build.main);
  `build.seed_vals` now returns empty for a set without episodes (the registered tables crashed on partial results).
  Tested end to end on synthetic episodes in the scratchpad (deleted; no numbers kept).
- Prereg amendment A8: the extension summary (24 benchmark sets, average ranks, Friedman / Nemenyi, BRACE position)
  fixed before any evaluation.

## 2026-11-18 23:15 IST
- 23:06 V2_EVAL_READY (all 8 per-day simulators; the parallel 05-18 / 06-12 builds finished first, no duplicate).
  Core evaluation (ev_dgx, 288 jobs) running, about 3.5 min per job; sp (e01, e02, realism by day) started.
- Episode check on the first results (e5_knn, IEX, CHI-X, untouched): every order completed, all costs finite,
  expected assets and horizons, 1,024 / 2,048 episodes per policy.
- One training failure so far: a3@qrr_s4 on the small 1g.45gb slice (9316) after 442 s, log overwritten by the
  successful rerun in 9315 (likely the slice's memory; a3 needs about 20 GB RAM). Nothing lost.
  run_jobs.py reports failures as "ERR", not "FAIL" - monitoring fixed.
- Extension training: t3a done except one SNES seed; t3b (110 hybrids, about 15-18 min each) next.

## 2026-11-19 03:35 IST
- 03:17 V2_DGX_DONE. Every core list complete by the runners' own done check: t1 48/48, t2 10/10, sp 3/3,
  ev_dgx 288/288, ev_cl 48/48. Extension training complete: t3a 91/91, t3b 110/110, t3c 2/2. Only one failure in
  all of it (a3@qrr_s4 above, rerun).
- 9270 (3g.90gb) ended with state OUT_OF_MEMORY: slurm counts 4 oom_kill events over the job's whole life; they
  belong to step 9270.11 (18:58-20:36, 45 GB, the earlier simulator build that evalfix redid). No list job failed.
  The keeper resubmitted the slice (9341, pending on priority).
- Incident (03:17-03:26): 9315's batch script is the submitted (older) helper. Its lists ran out at 03:17 and its
  EXIT trap sent `quit` to the job's MPS daemon, which then refused new clients (CUDA error 805) while waiting for the
  running ones, after which the batch script would have exited and ended the 2-GPU job 5.5 h early.
  Actions: stopped the blocked batch shell (SIGSTOP; the job keeps its allocation to its 08:50 limit); paused the
  ext / fill runners so they could not burn through the list with 805 errors; let their in-flight evaluations finish
  (all recorded done); killed those two steps; started one runner with a private MPS daemon
  (`MPS=own` in scripts/v2_dgx_lists.sh, new option), 5 per GPU, lists ev3 ev3m. A test runner that joined the old
  daemon failed 131 jobs in 2 s each before it was cancelled; failures release their claims, and the new runner
  released the 4 stale claims at start, so those jobs are simply still to do (checked by run_done counts later).
- Report: `python -m brace.v2report.build` run on the DGX (in 9315, 4 spare CPUs, no GPU) on the complete core
  results. The DGX venv lacked `tabulate` (pandas to_markdown): installed tabulate 0.9.0 there.

## 2026-11-19 07:00-08:05 IST - amendment A9 (user: "do both": more held-out stocks and replay of real books)
- configs/v2_prereg.yaml A9 written 07:06 (sha in logs/prereg_A9.sha256) before anything of A9 ran; exploratory,
  after the core results; all 63 methods, frozen policies. Clarification 07:23 (before the selection was computed):
  other share classes of a study company excluded (GOOGL).
- (a) Selection: tools/itch_symstats.c (new, per-symbol ITCH activity) over 2025-11-28 and the 8 test / later days
  (cluster CPU job 153745); scripts/a9_select_ho40.py: 983 eligible, the top 40 all trade on all 8 days (ranks 1-40):
  ADI AMAT APLD APP BKR CIFR COIN CORZ CRWV DKNG DXCM FISV FTNT GILD HOOD LRCX LULU LYFT MCHP MRNA MRVL MSTR NTNX ON
  OPEN ORLY PANW PLTR RIVN SHOP SMCI SNDK SOFI STNE TMC TXN UPST WBD WDC ZS (markets/ho40/selection.csv).
  configs/base.yaml v2_markets.ho40 (tickers quoted: YAML read ON as a boolean - first rebuild jobs ran with 0
  symbols, cancelled). Books: scripts/a9_itch_convert.sh (study tools unchanged, 4 symbol groups rebuilt in
  parallel, ~5 min per day). Events: scripts/v2_market.py ho40 (array 153773 after the rebuilds); brace.data.itch
  process_asset: AssetMeta falls back to the first split when a market has no training split.
- (b) Replay: src/brace/replay/replay.py (ReplaySim / ReplayEnv: recorded events through LOBSim._apply, book reset to
  the record after every event, recorded reference price, instant refill after the policy's market orders, CUDA
  graph; windows cached per set in results/replay_windows with a build lock), src/brace/replay/checks.py (checks
  i-iv + gate), sets rp_* in brace.exp.evaluation (REPLAY_MATCH: matching simulator sets), lists ev5c (checks) ->
  ev5g (gate, writes logs/A9_REPLAY_CHECKED only if all pass) -> ev5 (170 jobs) and ev4 (100 jobs, forty stocks,
  gated on logs/A9_HO40_READY).
- Checks on n65 (CSCO, PEP, 64 episodes): (i) 705,941 events, 0 mismatches; (ii) TWAP replay vs direct max
  4e-6 hs; (iv) graph = eager exactly (also TWAP with limit orders), 10x faster; (iii) diagnostic 99.9 %.
  On the DGX (all assets of each set): rp_untouched_test passed; (iii) 72 % for the untouched stocks.
- Cluster GPUs unusable now (scheduler estimate 2-14 Dec: higher-priority pending jobs hold the GP100 / n84 nodes;
  n72 drained "SlurmdSpoolDir is full"); A9 runs on the DGX. 9315: runner "a9" (MPS=join:r2, BRACE_STOP_MARGIN=600,
  new override in run_jobs.py). v2_dgx_helper.sh (used by the keeper for new DGX jobs) now runs ev5c ev5g ev5 ev4
  beside ev3 / ev3m (PA=3 per GPU) and counts them for V2_ALL_DONE.

## 2026-11-19 08:05-09:05 IST - A9 running
- Replay checks on the DGX (64 episodes, every stock of each set): all 10 sets pass ((i) 0 mismatches on 252,351 to
  5,329,102 events per set; (ii) max 1.2e-5 hs; (iv) graph = eager exactly; (iii) 0.63-1.00). Gate opened 08:26.
- Replay cost on the GPU: up to ~362k-450k recorded events in one episode window, all 2,048 episodes stepped in lockstep
  -> ~5 min per policy per set per process, ~100 B200-hours for all policies; the DGX drops to the small slice after 9315
  (ended 08:50; other users' jobs queued for its GPUs). Replay moved to cluster CPU nodes: the same code with
  BRACE_DEVICE=cpu (new switch: brace.utils.common.DEVICE, used by brace.replay and eval_job's load_policy). CPU vs GPU
  (scripts/a9_cpu_vs_gpu.py, results/v2/a9/cpu_vs_gpu.json): TWAP and PPO-then-ES identical; PPO / BRACE ~0.02 hs apart
  in the mean (near-tied greedy decisions) -> every replay result from CPU; the 39 rp_test results computed on the GPU
  moved to results/a9_gpu_replay/ (cross-check only); DGX replay list retired (jobs_v2_ev5.jsonl.moved_to_cluster_cpu).
- 30 CPU workers (week partition, not preemptible; scripts/a9_cpu_worker.sbatch, 3 processes each) on ev5; window
  caches pre-built per set (scripts/a9_build_windows.sbatch, one set per task; 3-8 GB each).
- Forty stocks: books (320 stock-days), events and tables done on the cluster. Fixed two latent bugs that only bite a
  market without a training split: process_asset's AssetMeta (uses the first split) and fit.split_constants
  (bs.get(key, bs["train"]) evaluated the default eagerly). Price-move fit on the DGX small slice in 6 parallel groups
  (scripts/v2_market.py fitpart / fitmerge, same function and settings); scripts/a9_ho40_finish.sh merges, saves the
  simulators, opens ev4 on the DGX (A9_HO40_READY) and the forty stocks' replay checks on the cluster (A9_HO40_SIM).
- DGX jobs read configs from ~/brace_dgx/v2/run/configs (not code/configs): base.yaml / v2_prereg.yaml copied there
  (the forty-stock sets were missing).
- 9347 (medium) hit its 5 h limit 08:34; keeper started 9356 (12 h) with the new helper; extra runner ev3x (3 per GPU)
  added there while its A9 chain waits for the forty stocks.
- docs/EXPERIMENTAL_DESIGN.md: section 10 (A9 design, checks, status) and updates to sections 2-9.

## 2026-11-19 09:05-11:50 (A9 running; two fixes after a file-system outage)

- Forty stocks: price-move fit done 09:47 (6 parts merged; sim_params_ho40_{test,oot}.pt). scripts/a9_ho40_finish.sh
  then stopped at its copy step only because code/data/processed and run/data/processed are one folder on the DGX
  (symlink; cp refuses to copy a file onto itself). Finished by hand at 11:33: A9_HO40_READY (DGX), simulators and fit
  records copied to /wd, A9_HO40_SIM. ev4 (66 simulator jobs, about 270 s each) running on 9356 (3 per GPU); extra
  runner ev4s added on 9316 (2 per GPU; its fit parts are done).
- /wd outage around 10:14 on some cluster nodes (n182, n191, n183): "Permission denied" / "Transport endpoint is not
  connected". About 30 replay jobs stopped and 15 runners crashed out of ev5 (their workers moved on to the 40-stock
  lists and waited there). Per-policy outputs are saved one file each, so nothing evaluated was lost. 11:35: 24 dead
  claims released (runner and job gone on their hosts, checked with ps on every node); 3 jobs still running from a
  crashed runner on n182 (heldout_test x0, x1, x15) had their claims pointed at the live processes (x0's claim was
  read stale on n182 and released, so its last policy may be evaluated twice - same result, written atomically).
  12 extra ev5 runners (srun --overlap, 3 processes each) in the idle allocations; 16 more workers (week). The worker
  script now runs ev5 without the end barrier and restarts a runner that exits with an error (up to 3 tries).
- Forty-stock replay checks: the first runs failed at check (iv) (CUDA-graph vs step-by-step), which needs a GPU; the
  CPU has no graph mode and every CPU evaluation is the step-by-step replay that (i) and (ii) test, so (iv) is marked
  not applicable on CPU (src/brace/replay/checks.py). gate() had always written A9_REPLAY_CHECKED; it now takes the
  marker (the 40-stock gate writes A9_REPLAY_CHECKED_HO40; logs/jobs_v2_ev5hg.jsonl updated, old copy kept). Rerun
  11:43: both pass ((i) 0 mismatches, (ii) max 4.5e-6 hs, (iii) 0.926 / 0.877). ev5h (34 jobs) open since 11:46.
- v2report/a9.py checks table shows "n/a (CPU, no graphs)" for (iv) where it does not apply.
- First complete replay set, rp_untouched_test (all 63 methods, 2,048 episodes): see RESULTS when the report is built.

## 2026-11-19 15:10-15:30 (A9: the last eight replay jobs restarted; more DGX runners for ev3 / ev3m)
- ev5 stood at 162 / 170. Six jobs (rp_heldout_test x4, x8, x12, x14; rp_heldout_oot x9, x11) had stopped writing
  at about 13:35: their runners (srun --overlap steps launched from n65) were gone on n191 and n182, with the claims
  left behind. Two more (rp_heldout_oot x13, x15) were alive on n91 but had not finished a policy in 81 min: n91 is
  a Xeon E5620 (2010, no AVX); the same jobs take ~14 min to load plus ~7 min per policy elsewhere. Worker 153902
  (n91) cancelled, the eight claims released by hand. Releasing them also let the 15 idle old-script workers pass
  their end barrier and exit, which took down the first rescue runners started inside them (srun steps); those
  claims were released again. The eight jobs now run in three sbatch workers on lowpr: 154326 (n174, Xeon Platinum
  8360Y), 154354 (n176) and 154355 (n177, Xeon Silver 4314); a week-partition worker would only have started at
  21:16. 26 policies were left (13-14 of 16 saved per job, 10-11 for x13 / x15); eval_job skips saved policies.
  Lesson: check the CPU (lscpu, AVX) of a node before using it for CPU evaluation; avoid n91, n105.
- DGX: ev4 complete (66 / 66). The full-B200 job 9445 started at 15:11 (12 h; the keeper's last submission before
  the DGX login node went unreachable at 12:46 stayed queued and started). Every evaluation process is one CPU core
  at 100 % (a job takes ~860 s on a full B200 as on a MIG slice), so two more ev3 / ev3m runners (ev3y, ev3z, 3 per
  GPU each) run inside 9445: 18 processes on its 24 cores. ev3 1,206 / 1,293 done at 15:15; ev3m (321) starts after it.

## 2026-11-19 17:26-17:35 (DGX complete; the last replay policies split; report build started)
- DGX: every list done at 17:26 (ev3 1,293 / 1,293, ev3m 321 / 321, ev4 66 / 66, no failures; V2_ALL_DONE). ev3m took
  under an hour (jobs ~690 s, 24-30 processes). v2_sync.sh made its final pull after V2_ALL_DONE. Checked after the
  sync: all 168 + 34 replay job records (ev5, ev5h) come from cluster CPU hosts and every done job has all its episode
  files (the GPU replay outputs of the morning stay aside in results/a9_gpu_replay, not used).
- ev5 168 / 170. The two left (rp_heldout_oot x13, x15, n177) needed 76 min for one policy, so the seven policies they
  had not reached yet run as single-policy jobs (logs/jobs_v2_ev5split.jsonl; records eval_rp_heldout_oot_x13_* /
  x15_*): 3 in sbatch 154598 (n176), 4 in a step of 154355 (n177). eval_job runs one discarded warm-up evaluation
  per process (every policy gets the same draws wherever it runs) and skips a policy whose file appeared meanwhile;
  files are written atomically. A first 7-slot worker on n176 was cancelled while loading: the node had 56 GB free
  for ~61 GB. The three old idle barrier workers (153850, 153855, 153856) cancelled.
- python -m brace.v2report.build (core + extension; replay is a9.py) in sbatch 154599 (n45), log
  logs/v2_report_build_154599.out.

## 2026-11-19 18:00-21:40 (A9 evaluations complete)
- Core + extension report built 18:21 (sbatch 154599, n45): 28 tables, 13 figures; core verdicts unchanged.
- Split worker 154598 (n176) was killed at 18:03 (signal 9, batch step CANCELLED, MaxRSS 25.6 GB; the node was short
  of memory). Its three policies (dqn_ga s3 / s4, a4_es s1) were rerun on n191 (sbatch 155123) and finished at 18:47,
  19 min including loading. n177 (step in 154355, two original jobs plus four split jobs on 8 cores) was far slower
  (51 min to 2 h 10 min per policy). The last two files (a4_es@qrr_s0, dqn_ga@qr_s2) were written on n177 at 21:31 and
  21:38 by the original x15 / x13 jobs, which then wrote their records: ev5 170 / 170, ev5h 34 / 34, all 3,132 replay
  episode files present (list: logs/a9_expected_files.txt). Reruns of those two on n191 (sbatch 155823, list
  logs/jobs_v2_ev5split2.jsonl) were cancelled while still loading, so nothing was written twice; the n191 barrier
  worker 155123 cancelled. Split records eval_rp_heldout_oot_x13_dqn_ga_qr_s2 / x15_a4_es_qrr_s0 do not exist (those
  steps ended with 154355); their files came from the original jobs.
- python -m brace.v2report.a9 in sbatch 155824 (n80, started 21:39; it checks first that every replay file exists).
- 21:44 A9 report done (results/v2/A9.md, TA0-TA4, FA1; numbers_a9.json); all twelve replay check sets pass.
  Exploratory companion added after seeing the A9 tables: scripts/a9_cvar_summary.py (TA5_replay_rank_summary,
  numbers_a9_ranks.json; run on a cluster CPU node, log logs/a9_cvar_summary.out): average ranks over the eleven
  replay sets for mean cost and CVaR95, and simulator-vs-replay Spearman per matching pair (CVaR95 0.78-0.96 on all
  11 pairs; mean cost -0.79 to +0.84). docs/EXPERIMENTAL_DESIGN.md 10.4 (results) and 10.5 (status) updated.

## 2026-11-20 08:20-09:00 (amendment A10 started: BRACE-focused follow-up, exploratory)
- User (2026-11-20): paper about BRACE, not a benchmark paper; asked for the three analyses (perturbation intervals,
  ablation, fill-rate diagnosis of the IEX / CHI-X losses) and for PPO trained on BRACE's simulator.
- 08:30 A10 written into configs/v2_prereg.yaml BEFORE anything ran (sha256 + time in logs/prereg_A10.sha256; the
  file before the edit kept as logs/v2_prereg.before_A10.yaml). Registered verdicts unchanged; no retraining or tuning
  of the 63 methods; stack@qrr_s0..s4 = method stack, family qrr, BRACE's seeds, no overrides.
- Code: src/brace/exp/a10.py (lists t10, ev10 [57 jobs, the 51 simulator sets of brace incl. e8], ev10r [12 replay
  sets], fd10 / fd10q / fr10 / fr10q [fill diagnostics]; fills_job = eval_job + read-only fill-counter tap),
  src/brace/v2report/a10.py (report -> results/v2/A10.md, TB1-TB5), scripts/a10_dgx_job.sh (DGX slice job with a
  self-test: fills_job must reproduce stored v2_test costs exactly), scripts/a10_dgx_watch.sh (n65, light: submits the
  DGX jobs when a QoS has room, pulls A10 files back, writes logs/A10_T10_DONE), scripts/a10_cpu_worker.sbatch
  (replay lists on cluster CPU; fr10 gated on logs/A10_CPU_SELFTEST_PASS, ev10r / fr10q on logs/A10_T10_DONE).
- brace.v2report.build.load now skips stack@qrr_* files (they would otherwise be pooled with stack@qr under method
  "stack"); only brace.v2report.a10 loads them, as method stack_qrr. Published tables unchanged.
- Compute: DGX QoS now allows ONE submitted job per user per QoS (qos_full cpu 24, medium 12, small 6); all three were
  held by the user's own mscl-gpu (to 18:57) and v31-tilt (to 12:17) jobs, not touched. Cluster GPUs: scheduler
  holds n72 until 19:02 and n71 / n74 / n77 for days. Cluster CPU: the user's mscl ABIDES array (157245, 263 tasks)
  fills the 50-jobs-per-user limit; A10 CPU jobs (self-test 157700, workers 157736-157743) queue behind it.
- 09:03 CPU fill self-test passed (157700, n184): fills_job on rp_chix_test gives exactly the stored replay costs for
  ac_cal@qrr_s0 and brace@qrr_s0 -> logs/A10_CPU_SELFTEST_PASS; fr10 (15 jobs) started on 8 CPU workers (n184, n189).
- 09:08 a small-b200 slot freed: watcher submitted the main DGX job 9501 (1g.45gb, 6 CPUs; runner A 2 slots: t10 ->
  ev10 -> fd10q; runner B 1 slot: fd10). DGX self-test passed 09:10 (v2_test, identical costs for ac_cal and brace).
  Training ~12 s per PPO iteration (20 iterations). Medium / full slots follow when the user's jobs end (12:17 / 18:57).
- 09:11 interim A10 report (157750) on the stored results: TB2 perturbation intervals and TB3 ablation counts done;
  stack@qrr columns "missing" until its runs exist.
- 09:12-09:20 t10 done on DGX 9501: stack@qrr_s0..s4 trained (202-249 s each, 1g.45gb slice), A10_T10_DONE written,
  ev10 started. 09:21 medium-b200 freed (the user's v31-tilt ended): watcher submitted helper job 9502 (3g.90gb,
  4 slots: fd10 -> ev10 -> fd10q). 09:21 the five policies synced to the cluster: ev10r / fr10q released on the CPU
  workers. Progress check: logs/a10_status.py.
- 10:33 interim A10 report (157987). The fill check found 5 of 495 files not bit-identical: brace_es@qrr_s0..s4 on rp_test.
  - They differ by at most 7.6e-6 hs per episode and have the same mean cost.
  - In 5 of 2,048 episodes of seed 0 there is one market order more or fewer, of near-zero size.
  - They are the only fill-list files whose stored copy came from n45 (eval_rp_test_x15); the stored files from n5 and n20 reproduce exactly on n184.
  - Test fills_job brace_es@qrr_s0 on n45 (job 157999 -> logs/a10_es_n45/) is queued: n45 is busy, and Slurm estimates a start on 2026-11-22.
- Report fixes (src/brace/v2report/a10.py), no result changed:
  - TB5 now reports the per-episode cost gap and the number of episodes whose order counts changed.
  - TB4 counts limit volume below 1e-3 units as zero (float32 residue of filled − market − clean-up, at most 6.1e-5 units).
  - TB4 shows a seed's fill rate only if that seed posted at least 1 unit; this cell had shown −2 for brace_es s0 on v2_heldout_test, which posted 1.2e-5 units.
- 10:42 all 146 A10 jobs done, no failures. The watcher made its final sync and exited. DGX jobs 9501 and 9502 ended.
- Final report runs: 158017 and, after the TB5 wording change, 158040. Summary in docs/EXPERIMENTAL_DESIGN.md §11.

## 2026-11-20 — Amendment A11: per-dataset replication (all 64 methods trained and tested inside IEX, CHI-X, Nasdaq-40)
- 13:36 A11 appended to configs/v2_prereg.yaml before any A11 step (backup logs/v2_prereg.before_A11.yaml, hash
  logs/prereg_A11.sha256). Predictions P1-P5 are registered there. The user chose: all 63 methods plus the A10
  control; datasets IEX, CHI-X and the forty Nasdaq stocks. A12 (a simulator with fill-calibrated limit orders) will
  follow, registered separately.
- Study roots /wd/users/s24124/BRACE_A11/{iex,chix,nas40} (scripts/a11_make_config.py). Roles: IEX = the main study's;
  CHI-X 16 training + 5 held-out (ABX CNQ CNR PPL SHOP); nas40 after its book rebuild.
- Compute situation: the user's own e6ab_ddqn_it1 array holds all 50 cluster job slots (197 more tasks queued), and the
  user's jobs hold the three DGX slots (mscl-e6 on full until about 15:10; v31-tilt on medium and small for about 23 h).
  Nothing of theirs is touched.
- Queued on the cluster: nas40 book rebuild of the 12 training and validation days (scripts/a11_itch_convert.sh, jobs
  159750-159761), then the roles job 159873 (atlas statistics plus the final config; after the rebuilds).
- DGX side: scripts/a11_dgx_job.sh runs one pipeline per dataset (data -> calibration -> training -> evaluation),
  using src/brace/exp/a11.py. On n65, scripts/a11_watch.sh (log logs/a11_watch.log) pushes the books and configs,
  submits the jobs when a QoS frees, pulls results back, and releases the CPU replay workers
  (scripts/a11_cpu_worker.sbatch). Status: `cd ~/brace_dgx/a11 && python3 code/scripts/a11_left.py --detail` on the DGX.
- Lists per dataset: d (one data job per stock), c1 / c2 (calibration), tA 144 + tB 120 + tC 2 = 266 training jobs,
  ev about 1,700 simulator evaluation jobs (day sets last), evx 442 (Nasdaq-trained policies), fd / fr (fills), evr / evxr
  68 + 68 replay jobs (cluster CPU).
- 14:18 nas40 book rebuild and roles done (the user's array had freed cluster slots): 21 of the 40 stocks traded on
  every training and validation day (the 19 listed after 2019 drop out). Held out: AMAT, LRCX, MSTR, TXN, ZS. All
  three datasets pushed to the DGX.
- DGX QoS limits read from the scheduler: one job per QoS per user, up to 2 GPUs per job (qos_full: cpu 24, mem 192G).
  A11 jobs now ask for 2 GPUs. The user (15:50): "I can use count of 2 full 2 small and 2 medium so use that".
- 14:45 first slice job 9514 (1 small slice) cancelled by me: the critical path would have landed on the 1/7 slice.
  15:15 data-only job 9525 on 2 small slices: OUT_OF_MEMORY at 45 GB. My error: 3 datasets x 6 processes at once.
  7 stocks were left (iex AAPL GOOG INTC, chix ENB, nas40 MCHP MSTR ON).
- scripts/a11_dgx_job.sh rewritten with three roles:
  - main: 2 full B200s, or 2 medium slices while the full QoS is taken; runs everything, datasets in parallel.
  - help: 2 medium slices next to a main job; training and evaluation after calibration.
  - lite: 2 small slices; data and calibration one dataset at a time (chix, iex, nas40) with few processes, then the
    shorter trainings (no evolution / hybrid / ensemble runs).
- 16:11 lite job 9532 started on 2 small slices. The full B200 is held by the user's mscl-e6b (about 21:10) and the
  medium slices by v31-tilt (about 21 h); the watcher takes each QoS as soon as it frees.
- Main-study calibration times on a GTX 1080 Ti (about one small B200 slice): residual 13 min, boot0 10, boot1 7,
  others 1-5 min; about 50 min per dataset plus the assembly.
- 16:57 boosters (scripts/a11_boost.sh) joined the running jobs 9537 (medium, +3 processes per slice) and 9532 (small,
  +1, light lists); the watcher now asks full P=7, medium P=5, small P=2 per GPU. 17:28 the full B200 pair freed early:
  main job 9544 (P=7). The pace is set by the CPUs per QoS (24 / 12 / 6), not the GPUs (full B200s at 100 %).
- Calibration took about 2 h per dataset (assembly with day tables about 1.5 h): nas40 done 19:17, chix 21:05,
  iex 22:21. nas40 training (266 jobs) took 1.5 h (19:18-20:45); jobs run 2-10x faster than in the main study (same
  20 PPO iterations, fewer simulated events per episode, a less crowded DGX).
- 22:25 BUG FOUND AND FIXED in the evaluation of the Nasdaq-trained policies (run-id tag nas, symlinks to the main
  study's files). brace.exp.common.load_policy took a policy's base (hybrids), members (ensembles) and behaviour prior
  from the folder of the root evaluating it, not from the study the policy was trained in:
  - every hybrid and ensemble (122 of 266) would have run on the dataset's own base policy, on the DGX and on the cluster;
  - on the cluster also the prior-based policies (residual neural and evolution-on-prior, every root's prior path
    points to the DGX) fell back to the dataset's own prior.
  Found from 7 replay jobs that failed at 19:30 with "No such file ... nas40/checkpoints/policies/a2c@qr_s3.pt"
  (asked for while evaluating a2c_ga@qr_nas_s3); their retries at 20:23 succeeded only because the nas40 policies had
  been pulled by then - wrongly. Fix: a policy reached through a symlink takes its base, members and prior from the
  checkpoints folder of the file the link points to (load_policy(_home), build_ac(home)); the job log says
  "linked policy <name>: base / members / prior from <folder>". Checked: all 532 policies of nas40 (266 nas + 266
  trained there) load only files of the right study on the cluster and on the DGX (chix 406 so far); unlinked
  policies load exactly as before.
  - DGX: the evx lists were gated (jobs_a11_evx.jsonl.wait -> logs/A11_NASFIX_OK) before any of them started; no nas
    result had been computed there. Fixed common.py copied; gate opened 22:33.
  - Cluster: the 18 replay workers were cancelled 22:32; every replay output of the nas policies made before the fix
    (nas40 and chix 56 chunks each, iex a few; episodes, registry records, failure records, job logs, stale claims)
    moved, not deleted, to <root>/results/_superseded_nasfix_20261120/. None of these numbers was used. 18 new
    workers (12 CPUs, 4 slots each) redo them with the fixed code; the replay of the dataset-trained policies (evr)
    was not affected.

## 2026-11-21 — Amendment A12 started (fill-calibrated simulators, trade-through replay rule); A11 finishing
- 06:00 A11 state: nas40 and chix DGX lists complete (0 failed); iex ev 1126/1462, then evx, fd. Cluster: nas40 evxr
  64/68 (4 jobs held by stale claims of a dead runner, pid 1340652 on n176 -> moved to
  BRACE_A11/nas40/logs/claims_stale_20261121, one worker resubmitted), iex evr 42/68 (2 extra workers added).
- User asked why the small MIG slice shows low use: nvidia-smi reports [N/A] utilisation for MIG instances (not 0); the
  qos_small job has 6 CPUs, and each simulation process is CPU-bound (one core at 100 %), so it runs ~4 processes vs
  ~18 on the full job. Node CPU load 40 / 42 allocated cores.
- A12 design diagnostic (training days only, /wd/users/s24124/BRACE_A12/diag, probe_train.py): under the registered
  replay rule a resting order is dropped when the recorded price moves through it - 45 % of posted L1 volume on the
  main study's training days (IEX 52 %, CHI-X 35 %, nas40 27 %). L1 fill: registered / trade-through at recorded bids /
  QR, QR-R simulators: main 0.15 / 0.23 / 0.38, 0.34; IEX 0.05 / 0.14 / 0.09, 0.16; CHI-X 0.16 / 0.36 / 0.37, 0.23;
  nas40 0.16 / 0.25 / 0.40, 0.23. The A10 'simulator fills 3-6x too often' compared with the pessimistic end.
- Code (staged in BRACE_A12/stage, installed 06:3x with atomic renames; backups in BRACE_A12/backup_before_a12):
  sim/core.py fill_eta artifact (skip with probability 1 - eta when a market buy reaches the policy's order),
  sim/factory.py fill_eta_tensor / with_fill_eta (only when the root's config has v2.a12_fill_eta), exp/methods.py
  (BRACE adversary env gets the same artifact), replay/replay.py fill_rule tt + shared windows (win_name),
  exp/evaluation.py rp_tt_* twins of every replay set, exp/a12.py (probes, fits, assembly, lists). Check on a CPU node
  (diag/test_equiv.py, logs/eq_*.log): default paths bit-identical to the previous code (QR, QR-R, registered replay);
  eta = 1 / 0.5 / 0 -> L1 fill 0.38 / 0.22 / 0; tt raises replay L1 fill 0.20 -> 0.27.
- 06:34 A12 registered in configs/v2_prereg.yaml (hash logs/prereg_A12.sha256, backup logs/v2_prereg.before_A12.yaml),
  predictions Q1-Q6, before any A12 job.
- Roots (scripts/a12_make_roots.py): BRACE_A12/{main,iex,chix,nas40} (fill-calibrated) and {..}_orig (source policies
  under the tt rule). Cluster workers (scripts/a12_cpu_worker.sbatch): pr probes (4 roots), orig chk / evo / fro
  (13 workers). Cluster CPU cap: 300 CPUs per user (QOSMaxCpuPerUserLimit) is binding; two diag probes cancelled.
- Calibration split so that training does not wait for the slow unseen families: f (qr, qrr, hawkes, sdhawkes, mdqr)
  -> g (fill_eta.json, checks, prior + kappa range) -> training; f2 (gen, knn, abm) -> g2 (all families, eval lists)
  next to the training. DGX: scripts/a12_dgx_job.sh, watcher scripts/a12_watch.sh (n65), counter scripts/a12_left.py.
- Code test on the DGX (test root ~/brace_dgx/a12/test_chix, 256 episodes, 2 bisection steps, inside job 9544):
  qr 78 s, qrr 55 s, hawkes 493 s, sdhawkes 623 s, mdqr 127 s, gen 34 s, knn 93 s, abm 76 s; assembly (train)
  557 s incl. prior refit; assembly (all) wrote ev 677 / fd 1 / evr 136 / fr 2 jobs. Whole chain 2135 s, no error.
- Reproduction check (orig roots, list chk): twap_l1@qrr_s0 and brace@qrr_s0 on rp_test give episode costs
  identical to the source study on all 2048 episodes (main, chix), so the orig roots differ from the source only by
  the replay rule.
- 07:05 watcher started (n65 pid 1524778, logs BRACE_A12/logs/a12_watch.log); all four roots pushed by 07:16.
- 08:50 A11 DGX lists complete (iex last; 0 failed); A11 watcher final pull 08:56. The lite A11 job 9532 still held a
  runner of the finished chix tA list (0 % CPU) -> cancelled (all its lists complete) to free qos_small.
  Every A11 list on the cluster copies complete with 0 failed. A11 report parts (brace.v2report.a11) re-run for
  chix, iex, nas40 on the final data (sbatch 162652-4).
- 08:51 A12 DGX jobs 9570 (full, main), 9571 (medium, help), 08:55 9572 (small, lite); fits f running.
- 09:10 A11 report: results/v2/A11.md + numbers_a11.json (brace.v2report.a11 part per root, then combine; tables
  BRACE_A11/<ds>/results/v2/tables/A11_*.csv). Verdicts as registered (IEX / CHI-X / Nasdaq-40):
  P1 not met / not met / not met (brace - stack@qrr mean below 0 on 0 of 6 perturbation sets everywhere);
  P2 met (11 below, 0 above) / not met (0 below, 5 above) / met (12 below, 0 above);
  P3 met (0 of 4) / not met (2 of 4, differences -0.02 and -0.04 hs) / met (0 of 4);
  P4 not evaluable (BRACE posts no limit orders on v2_test in any seed; rp_test 0.193) / met (0.299 vs 0.318) /
  met (0.216 vs 0.449); P5 met (4 of 4) / met (4 of 4) / met (3 of 4).
  Report-only changes in combine: P4 with an undefined fill rate is labelled 'not evaluable' with the reason; the
  calibration paragraph gives counts per fitted set and the 10 worst records (all records in the CSV).
- 09:20 Replay throughput: a replay job uses 2 torch threads (exp/job.py), so the 4-slot CPU workers used ~7.5 of
  their 12 CPUs (sstat AveCPU). 10 extra orig workers with SLOTS=6 (main_orig 8, nas40_orig 2; 276 of the 300-CPU cap).
  Watcher replaced by restart: scripts/a12_watch_v2.sh (pid 1709084, ROLES_SENT=3; v1 pid 1524778 stopped while
  sleeping): fill-root replay workers SLOTS=6, CPUW main 12 / iex 5 / nas40 5 / chix 3 (= 25 workers, the cap).
  Chunk times (16 policies, tt rule): main ~1.6-1.75 h, nas40 0.75-1.15 h, iex ~0.9 h, chix ~0.45 h.
- 10:40 A12 calibration complete on all four roots (A12_CALIB_DONE; f, g, f2, g2 0 failed; main's hawkes / sdhawkes
  fits were the slowest, ~1.7 h). Pooled eta (median over training stocks): main qr 0.505, qrr 0.696, hawkes 0.379,
  sdhawkes 0.234, mdqr 0.383 (gen/knn/abm pending); nas40 qr 0.421, qrr 1, hawkes 0.27, sdhawkes 0.606, mdqr 0.308,
  gen 1, knn 0.309, abm 1; chix qr 1, qrr 1, hawkes 1, sdhawkes 0.541, mdqr 0.75, gen 1, knn 0.625, abm 1; iex 1 for
  every family (its simulators already fill below the tt replay; per-stock eta < 1 for some QR-R stocks).
  check_sim L1 fill (posted-weighted, train / val days), uncalibrated -> calibrated vs replay tt target:
  main qr 0.371->0.214 / 0.394->0.219 vs 0.220 / 0.282, qrr 0.338->0.203 / 0.412->0.297; nas40 qr 0.397->0.261 /
  0.428->0.265 vs 0.261 / 0.325, qrr 0.230->0.210 / 0.287->0.271; chix qr 0.378->0.332 / 0.345->0.315 vs 0.361 /
  0.338, qrr 0.224->0.226 / 0.189->0.192; iex qr 0.086->0.088 / 0.166->0.168 vs 0.141 / 0.154, qrr 0.153->0.092 /
  0.180->0.158. Training: nas40 tA 144/144 at 10:36 (started 09:08); main training starts 10:40.
- 11:20 Compute options reviewed for finishing A12 sooner (user: pick the best one). DGX GPUs: at the cap (2 GPUs per QoS
  in full, medium, small). DGX jobs are CPU-bound (42 CPUs of 224) -> bigger -c needs resubmission and the DGX login node
  refuses connections since 10:52. Cluster gpuq / lowpr GPUs (GP100, 1080 Ti): share the 300-CPU cap and the lists live
  on the DGX filesystem. Chosen: overlap the cluster replay of the fill-calibrated policies with the DGX training -
  the replay is the last step and the cluster CPUs fall idle from ~13:00 until A12_TRAIN_SYNCED.
  scripts/a12_replay_feeder.py (one cycle) + scripts/a12_feeder.sh (loop every 5 min, n65 pid 1894908, log
  BRACE_A12/logs/a12_feeder.log, stop file BRACE_A12/logs/FEEDER_STOP): releases an evr job once every policy in it is
  trained and copied back (train record done + checkpoint; hybrids / ensembles only after the earlier training lists are
  complete), writes the unchanged job lines to logs/jobs_a12_evq<k>.jsonl and submits a12_cpu_worker.sbatch workers
  (2 CPUs per slot) while the 300-CPU cap has room, main > nas40 > iex > chix; releases claims of cluster runners whose
  job is gone (lowpr preemption). Same run ids, so evr later skips these jobs. First cycle 11:19: ready nas40 64, chix 48,
  iex 24 (main's evr list not pulled yet: DGX unreachable); batch nas40 evq1 = 24 jobs, workers 162735-8.
- 13:50 DGX login node still refuses ssh (kex_exchange_identification) - nothing after the 10:42 pull can reach the
  cluster (pulled training then: main tA 3/144, nas40 tA 144/144 + tB 4/120, iex tA 90/144, chix tA 139/144; main f2/g2
  not done, so main has no evaluation lists). User: run on the cluster nodes as well. Cluster copies of the four
  fill-calibrated roots: scripts/a12_make_mirror.py -> BRACE_A12/<ds>_cl = the cluster root as it is now (config, data
  links, calibration, the pulled DGX training, cluster replays) without claims, runner logs, watcher markers and the
  resume states of unfinished trainings; logs/A12_SHARED.json = the policies both copies hold as the same file (main 3,
  iex 90, chix 139, nas40 148). The rest of A12 runs there on cluster GPUs with the same code, lists, settings and seeds:
  scripts/a12_gpu_worker.sbatch (P lanes per GPU sharing it through a CUDA MPS daemon; each lane asks
  scripts/a12_gpu_next.py for the next list: roots by priority nas40 > chix > iex > main (least work left first),
  f2 -> g2 (main), tA -> tB -> tC -> ev, fd as on the DGX, a list once the lists it depends on are finished; one slot
  per lane, no barrier, claims share the jobs; markers A12_TRAIN_DONE / A12_GPU_DONE; releases claims of hosts without a
  job of ours (lowpr preemption)). Jobs 162829 n69 (2 x GTX 1080 Ti, P=3), 162830 n72 (2 GPUs, P=3), 162831 n80 and
  162832 n81 (lowpr, 2 GPUs, P=2), 162833 n70 (1 GPU, P=2), 162834 n78 (Quadro GP100, P=3): 10 GPUs, 25 lanes.
  Speed (measured): one GP100 process without MPS 96 s per PPO iteration (a4@qrr, 100 % GPU) vs 57 s per process on the
  DGX; with MPS and 3 processes per 1080 Ti, ppo_es ~11 s per ES generation per process vs ~7.5 on the DGX -> one
  cluster GPU ~ 2 DGX processes, the 10 GPUs ~ 1/3 of the DGX jobs. Work left if the cluster does all of it (DGX
  process-hours, A11 / main-study timings): training nas40 13, chix 24, iex 60, main 67; simulator sets ~ 21 / 19 / 45 /
  ~40 -> nas40 and chix this evening, iex and main overnight at best.
  Copy of record per root, fixed now before any result of either copy: the copy whose complete training is on the
  cluster first (DGX copy: BRACE_A12/<ds>/logs/A12_TRAIN_SYNCED; cluster copy: BRACE_A12/<ds>_cl/logs/A12_TRAIN_DONE;
  mtimes). The other copy, where it completes, is reported as a reproducibility check (other hardware). A cluster copy
  stops at once when its DGX copy wins.
  Feeder v2 (scripts/a12_replay_feeder.py; v1 kept as a12_replay_feeder_v1.py; the running loop picks it up): serves
  main, main_cl, nas40, nas40_cl, iex, iex_cl, chix, chix_cl (a copy that lost the race last), evr and fr; episode and
  fill files of the shared policies are hard-linked between the two copies (eval_job / fills_job skip policies whose
  outputs exist; the replay of a policy depends only on its checkpoint and the set's common random numbers), and a job
  whose twin in the other copy is queued or running waits for it.
- 14:05 n70's second GPU is faulty (slurmstepd: "Failed to get device handle for GPU 1: Unknown Error"; jobs there die
  with "No CUDA GPUs are available"): 162833 cancelled after 3 failed starts (ppo_cma@qr_s4, ac_cem@qr_s1,
  ppo_cem@qr_s3 - they go back to the other lanes; their lane logs renamed *.bad_gpu_n70 so they do not count towards
  the give-up limit). n77 / n79 GPU jobs stay pending (Resources). Now 5 GPU jobs, 9 GPUs, 21 lanes.
  Expected if the DGX stays unreachable (cluster copies): nas40 and chix GPU lists done ~19:00, their replays ~21:00;
  iex ~02:00; main (f2 fits + all training) tomorrow late morning.
  Correction 14:10: 162830 (n72) was cancelled by root after 17 s - n72 drained "SlurmdSpoolDir is full" (node disk;
  admins). So 4 GPU jobs: 162829 n69, 162831 n80, 162832 n81, 162834 n78 = 7 GPUs, 17 lanes; the times above slip by
  ~1/3 (nas40 + chix GPU lists ~21:00).
- 16:10 nas40_cl training complete (tA 144, tB 120, tC 2, 0 failed; tB took 14:00-16:10 on the 17 lanes) ->
  A12_TRAIN_DONE; the DGX copy is not synced (DGX login still refused), so the cluster copy is nas40's copy of
  record. nas40_cl ev (677) started; evr 98/136, fr 1/2 (feeder + shared episodes). chix_cl tA 139/144 (the five
  a3@qrr seeds, it 8-13, ~4 min per iteration on a 1080 Ti lane), iex_cl tA 110/144, main_cl not started (priority).
- 18:51 nas40_cl GPU lists complete (ev 677/677, fd 1/1; A12_GPU_DONE); evr 132/136, fr 2/2. Its trainings by
  hardware: DGX 148 (pulled before the outage: B200 64, 1g.45gb 44, 3g.90gb 40), cluster 118 (1080 Ti n80 34, n69 32,
  n81 31; GP100 n78 21). chix_cl tB started only 18:45: strict root priority kept every lane on nas40 ev until its
  last free job was claimed (expected; no fault).
  Report-only change, brace.v2report.a12 (old file kept as BRACE_A12/diag/a12_report_before_cl.py): part <ds> [dgx|cl]
  reads the chosen copy (default: the copy of record) and records copy + training hardware; combine reports each
  dataset from its copy of record and, where the other copy has a part, its Q verdicts as a reproducibility check.
  Sbatch BRACE_A12/diag/a12_report.sbatch (DS, COPY). Test run on nas40_cl (163014, evr 132/136, provisional) works.
- 23:05 nas40 (cluster copy = copy of record) COMPLETE: every list 0 failed (evr 136/136, fr 2/2). Report part
  (163105, brace.v2report.a12 part nas40 cl): Q1 met (twap_l1 limit fill v2_test 0.272 / rp_tt_test 0.204 = 1.34);
  Q2 not met (calibrated brace - source brace above 0 on all 4 primary trade-through sets); Q3 not met (above 0 on 3,
  contains 0 on rp_test); Q4 not met (brace - ac_cal above 0 on all 4); Q5 not met (Spearman 0.70 calibrated vs 0.80
  source); Q6 met (CVaR95 brace - stack@qrr below 0 on 13 of 13). Trainings: DGX 148, cluster 118.
  chix_cl training complete 22:05 (A12_TRAIN_DONE; copy of record for chix, DGX still unreachable), evr 136/136,
  fr 2/2, ev 4/677 (one lane; the other lanes finish claiming iex tB first, then move up to chix ev).
  iex_cl tA 144/144, tB 60/120, evr 74/136; main_cl not started. DGX login refused at 23:03 (since 10:52).
- 02:20 chix (cluster copy = copy of record) COMPLETE, every list 0 failed. Report part (brace.v2report.a12 part chix
  cl): Q1 not met (twap_l1 limit fill v2_test 0.198 / rp_tt_test 0.330 = 0.60, below 1/1.5); Q2 not met (above 0 on
  rp_test, rp_oot; contains 0 on the held-out sets); Q3 not met (same pattern); Q4 not met (brace - ac_cal below 0
  on rp_oot only, above 0 on rp_heldout_test); Q5 met (Spearman -0.49 calibrated vs -0.61 source); Q6 not met
  (0 below, 0 above of 13). Trainings: DGX 139, cluster 127. iex_cl training complete 02:20 (A12_TRAIN_DONE; copy
  of record for iex), ev starting, evr 110/136. DGX login still refused at 02:20.
- 05:24 n80 NODE_FAIL (lowpr job 162831 gone, not requeued; n80 "Not responding"); its claims are released by
  a12_gpu_next after 15 min. 05:32 replacements: 163200 n75 (GP100, P=3) running; 163199 n72 cancelled by root after
  2 s - n72 drained again "SlurmdSpoolDir is full" (do not use n72). Now 4 GPU jobs (n69, n81, n78, n75) = 6 GPUs,
  16 lanes. Sticky lanes (a lane stays on its list until every job of it is claimed) put most lanes on main tA from
  ~02:00 (chix ev claimed out, iex tC still running): main f2 3/3, tA 120/144 at 05:31, iex ev 106/677.
  main_cl g2 (assemble_job phase all, no GPU) run on a CPU node (163198, BRACE_A12/diag/a12_cpu_list.sbatch):
  done 05:33, wrote main_cl's ev / fd / evr / fr lists, so the feeder can start main's replays as policies finish.
- 06:30 iex_orig evo 62/68: the six rp_tt_heldout_oot_o1..o6 chunks were claimed at 10:42 (21 Nov) by a cpu runner on
  n176 that died (lowpr; logs stop after the first policy link). The feeder releases stale claims only in the fill
  roots, so they sat there. Claims moved to iex_orig/logs/claims_stale_20261122/, worker 163220 (iex_orig, evo,
  6 slots). Other _orig roots complete (main 102/102, chix 68/68, nas40 68/68).
  Provisional iex part (cl copy; ev 175/677, fd 0/1): Q1 incomplete (fd), Q2 incomplete (3 of 4 below 0; the 4th set
  needs the six iex_orig chunks), Q3 met (4 of 4 below 0), Q4 not met (above 0 on 4 of 4), Q5 met (0.62 vs 0.44;
  v2_test 34/34 chunks complete), Q6 incomplete (5 below, 0 above so far). Note: every iex family's median eta is 1
  (its simulators already fill below the trade-through replay; only some QR-R stocks < 1), so iex's calibrated -
  source differences are mostly the retraining itself.
- 08:39 iex (cluster copy = copy of record) COMPLETE, every list 0 failed (iex_orig evo 68/68 after the stale-claim
  fix). Report part (cl): Q1 met (twap_l1 limit fill v2_test 0.118 / rp_tt_test 0.122 = 0.96), Q2 met (4 of 4 below
  0), Q3 met (4 of 4), Q4 not met (brace - ac_cal above 0 on 4 of 4), Q5 met (0.62 vs 0.44), Q6 met (12 below, 1
  above of 13). Trainings: DGX 90, cluster 176.
  08:40 main_cl tA 140/144: a3@qrr_s0-s2 and mopo@qrr_s0 were on n80 when it failed (05:24); their claims were
  released only at 08:34 (a lane asks a12_gpu_next only when it leaves a list; every lane sat on iex ev), so they
  restarted from the start at 08:34 and 12 of 16 lanes idled at the tA -> tB barrier. a12_gpu_next v2 (v1 kept as
  BRACE_A12/diag/a12_gpu_next_v1.py): tB is offered once every base policy its jobs load is trained (EVO_METHODS: one
  base per correction; none of main's 120 tB jobs uses a3 or mopo; 26 distinct bases, all done) - scheduling only, the
  jobs' inputs and results are unchanged. 08:45: 10 lanes on main tB.
- 08:44 oom-kill on n81 (62 GB): main's a3@qrr_s0, s1, s2 all restarted there at 08:34 and each needs ~15-25 GB of
  host memory; a3@qrr_s1 was killed (no Python traceback, so no failed record; dmesg: Out of memory, anon-rss 25 GB).
  Its retry started on n81 again with the node at 61/62 GB -> a12_gpu_next v3: a list whose free jobs are all a3 is
  offered only on a node with >= 30 GB available; a3@qrr_s1 moved to n75 (54 GB free): one-off list
  main_cl/logs/jobs_a12_tA1.jsonl (the same job line) run by BRACE_A12/diag/a12_oneoff_step.sh as an srun --overlap step
  of 163200 joining its MPS daemon (waits for the claim, then run_jobs), the n81 retry killed 08:51; n75 claimed it at
  08:51 (log main_cl/logs/a12_gpu_163200_x_tA1.out). n81 now a3 s0 + s2, 27 GB available.
- 09:28 n81 thrashing (FreeMem 225 MB, load 21 on 8 CPUs; slurmd step launch timed out): a3@qrr_s0 / s2 there had no
  output since 08:34. 162832 cancelled (n81 stays COMPLETING + NOT_RESPONDING); its unfinished claims moved to
  main_cl/logs/claims_stale_20261122; a3@qrr_s0 -> n69 (one-off step of 162829, list tA0), a3@qrr_s2 -> n78 (step of
  162834, list tA2), both started 09:34 (a3@qrr_s1 on n75 since 08:51): one a3 per node. To check when they finish:
  the train records of the three a3 runs must name n69 / n75 / n78 (the n81 processes must not have written).
  09:35 new GPU workers 163237 n66 (2 x 1080 Ti, P=3) and 163238 n80 (back from NODE_FAIL, P=2); 163239 n72
  cancelled by root again (spool full). Now 8 GPUs: n69, n78, n75, n66, n80; 22 lanes + 3 a3 steps.
- 13:22 main_cl training complete (tA 144, tB 120, tC 2, 0 failed; A12_TRAIN_DONE; DGX still unreachable, so the
  cluster copy is main's copy of record). The three a3 records name n69 (s0, 13:22), n75 (s1, 11:54), n78 (s2,
  12:37): the cancelled n81 processes wrote nothing (n81 has no job of ours, 52 GB free). main_cl ev started 13:22
  on all lanes; evr 72/204 (the rest released by the feeder now that every tier is done). Docs for the paper:
  docs/PAPER_POSITIONING.md (scorecard) and docs/PAPER_ABSTRACT_ALIGNMENT.md (framing inside the accepted abstract).
- 15:36 main_cl ev 156/677, evr 113/204 (19 feeder workers). Main's simulator chunks take 6-10x longer than
  nas40's (median per chunk: v2_test 567 s vs 85; v2_heldout_oot 2084 s vs 194), so ev ends ~20:00-20:30, not 17:00.
  New GPU worker 163345 on n71 (idle; 2 x 1080 Ti, P=3): 10 GPUs, 28 lanes; 288 of the 300-CPU cap.
- 18:10 main_cl ev 677/677 (the later sets ran far faster than the primary ones), fd running on n78 (~13 min),
  evr 176/204: the 28 chunks left are rp_heldout_* / rp_tt_heldout_* replays (~30 min per policy; claimed ~5 h ago,
  6-14 of 16 policies done; the slowest, on n5, would end ~02:00). Helper list main_cl/logs/jobs_a12_evh1.jsonl: for
  the 24 chunks with >= 4 policies left, the same eval_job on the not-yet-written policies in reverse order (rid
  eval_<set>_<tag>h). eval_job skips a policy whose episode file exists at the moment it reaches it, and the episodes
  do not depend on the order (warm-up evaluation), so the original chunk and its helper meet in the middle with the
  same results. CPU workers 163366-9 (main_cl, evh1, 6 slots each) start when the GPU jobs end after fd.
  18:15 second helper list jobs_a12_evh2.jsonl (16 chunks with >= 7 policies left: the remaining policies from the
  middle onwards, rid eval_<set>_<tag>m), workers 6 + 6 + 4 slots: up to three processes per slow chunk.
- 18:57 main A12 part (cl copy; verdicts final: Q1-Q6 depend only on brace / ac_cal episodes, fills and simulator
  sets, all complete; only other methods' held-out replay cells still running): Q1 not met (twap_l1 limit fill
  v2_test 0.385 / rp_tt_test 0.110 = 3.5; on the training days the calibrated L1 probe fill is 0.21 QR / 0.20 QR-R
  vs the replay target 0.22), Q2 not met (contains 0 on 4 of 4, median +0.17 hs), Q3 not met (contains 0 on 4),
  Q4 not met (above 0 on 4 of 4), Q5 not met (Spearman -0.74 calibrated vs -0.62 source), Q6 met (11 below, 0
  above). Trainings: cluster 263 (1080 Ti 180, GP100 83), DGX 3. Over the four datasets: Q1 2/4, Q2 1/4, Q3 1/4,
  Q4 0/4, Q5 2/4, Q6 3/4. Paper docs updated (PAPER_POSITIONING 2.7, PAPER_ABSTRACT_ALIGNMENT).
- 20:29 main_cl complete: ev 677/677, fd 1/1, evr 204/204, fr 2/2, 0 failed (helper workers 163366 / 163373
  cancelled afterwards: their remaining work duplicated finished files). 20:34 final main part (verdicts unchanged:
  Q6 met, Q1-Q5 not met; trade-through method counts 9 mostly cheaper / 30 mostly costlier) and
  `python -m brace.v2report.a12 combine` -> BRACE_A12/A12.md, results/v2/A12.md, results/v2/numbers_a12.json
  (4 datasets, each from its copy of record = the cluster copy; DGX login still refused). A12 COMPLETE.
  Still running (light, n65): watcher a12_watch_v2.sh (pid 1709084; pulls the DGX copies if the login returns, for
  a DGX-vs-cluster reproducibility check) and the replay feeder loop (pid 1894908).
- 20:34 DGX login answered once (flapping; the watcher's 20:33 check still failed). squeue there: 9570 / 9571 /
  9572 all PENDING with 0:00 elapsed (requeued), and dgx_a12.log ends 21 Nov 10:41 - the DGX itself went down
  shortly after the last pull, so nothing ran there for A12 after 10:42. The cluster copies were the only route.
  Left as is: when the requeued jobs start they redo the DGX copies (~10-12 h on the three QoS slots), the watcher
  pulls them and starts their replays, giving a DGX-vs-cluster reproducibility check (the cluster copies stay the
  copies of record; the A12 verdicts do not change). To stop it: kill the watcher (pid 1709084) first, since it
  resubmits a job to any QoS without one, then scancel 9570-9572 on the DGX.
- 22:15 Conference talk (20 min) in presentation/: main.tex (Beamer + TikZ, 17 timed slides + 3 backup), main.pdf,
  SPEAKER_SCRIPT.md (timed, 2,762 words), scripts/make_figures.py -> figures/fig_{impact,fills,adversary,rank}.pdf
  from the stored tables. Review fixed a mislabel also present in docs/PAPER_ABSTRACT_ALIGNMENT.md: "BRACE vs the
  same policy without the adversary" must use stack@qrr (high volatility -2.20, larger order -2.45), not PPO
  (-0.57 / -1.23, which also differs in training simulator). LaTeX: tectonic in a separate conda env /home/s24124/texenv.
- 2026-11-23 07:00 DGX back since 22 Nov ~20:58 (9570-9572 requeued, running ~10 h). DGX copies (BRACE_A12/<ds>,
  reproducibility check; the cluster copies stay the copies of record): nas40, chix, iex COMPLETE (A12_DGX_DONE; ev
  677/677, fd, evr 136/136, fr 2/2, 0 failed); main training 266/266 (synced 03:15), ev 300/677, evr 201/204, fr 1/2.
  Report parts (COPY=dgx) for nas40 / chix / iex: all 18 Q verdicts identical to the cluster copies; Q1 ratio
  1.337 / 0.600 / 0.963 (cluster 1.337 / 0.599 / 0.964); Q5 calibrated rho +0.674 / -0.491 / +0.631 (cluster +0.700 /
  -0.493 / +0.623); Q6 13/0, 0/0, 12/1 (same). Policies retrained independently on both sides (118 / 127 / 176;
  B200 vs 1080 Ti / GP100): per-policy mean cost difference, median |d| 0.003-0.033 hs, 90th percentile 0.03-0.26 hs,
  mean shift within +-0.011 hs (v2_test and rp_tt_test) -> hardware has no systematic effect.
- 07:05 main DGX copy: ev 300/677 on the DGX (~2.5 h left; all DGX lanes now on main), fd pending; cluster replay tail =
  eval_rp_tt_oot_x12 (12/16), eval_rp_tt_heldout_test_x12 (7/16), eval_rp_tt_heldout_oot_x12 (8/16), claimed 02:14 on
  n40 (~40 min per policy). Helper list main/logs/jobs_a12_evh1.jsonl (remaining policies reversed / from the middle /
  from one third; rids eval_<set>_<tag>{h,m,t}); workers 163739-40 (6 + 3 slots). Background task waits for main
  complete -> main dgx report part -> combine.
- 07:35 DGX released at the user's request (GPU under-utilisation complaint; only main's ev was left there and it is
  CPU-bound on the DGX): watcher a12_watch_v2.sh (pid 1709084) stopped first (it resubmits to any free QoS), then
  scancel 9570 / 9571 / 9572; DGX queue empty. Final pull of roots/main (watcher's rsync flags): main DGX copy ev
  387/677, training complete (266/266, all on DGX B200). Remaining 290 ev jobs + fd of the DGX copy run on cluster GPUs
  (evaluation is bit-identical across GPU types, tested 2026-11-12): scripts/a12_gpu_list.sbatch (ROOT=main,
  LISTS="ev fd", MPS), jobs 163743 n69, 163744 n71, 163746 n80, 163747 n81 (8 GPUs, 20 processes; 163745 n78 pending).
  First jobs OK at 07:44; ~90 min of work left. Background task bf7gkretd runs the main dgx report part and the
  combined report when ev / fd / evr / fr of BRACE_A12/main are complete.
- 07:48 User: run main's DGX-copy evaluation on the DGX again, without under-utilisation, resuming where the cancelled
  jobs stopped (so the DGX copy is DGX-trained and DGX-evaluated). Cluster eval workers 163743-7 cancelled (cluster
  root main ev 392/677 then; the 5 chunks they finished are recomputed on the DGX and overwritten by the pull). DGX QoS
  limits: per job cpu 24 / 12 / 6 (full / medium / small), 1 job per QoS, 2 GPUs per user. Right-sized jobs, ONE GPU
  each, processes = CPUs / 2: 9627 full (1 x B200, 24 CPUs, P=12), 9628 medium (1 x 3g.90gb, 12 CPUs, P=6), 9629
  small (1 x 1g.45gb, 6 CPUs, P=3), ROLE main / help / lite, DSL=main: they resume roots/main ev (387/677 done there;
  run_jobs releases the cancelled runners' same-host claims) and end after fd. B200 at 100 % GPU utilisation with 12
  processes (MIG slices report N/A). Pull-only loop scripts/a12_dgx_pull.sh (n65, log BRACE_A12/logs/a12_dgx_pull.log;
  no job submission) replaces the stopped watcher. bf7gkretd still runs the main dgx report + combine on completion.
- 08:54 DGX finished main's ev (290 jobs in ~66 min on the right-sized jobs) and fd; jobs ended by themselves; final
  pull 08:56; DGX free. 09:51 main DGX copy complete (evr 204/204 via helpers). 09:53 main dgx part + combine:
  results/v2/A12.md now carries, per dataset, the copy of record (cluster) and the DGX copy as a reproducibility check.
  ALL 24 Q verdicts identical across hardware (4 datasets x Q1-Q6). Main: Q1 ratio 3.497 (cluster) vs 3.498 (DGX); Q5
  calibrated rho -0.745 vs -0.672 (source -0.618; not met in both); Q6 11/0 in both; Q2-Q4 per-set locations identical.
  Independently trained policies (main 263, nas40 118, chix 127, iex 176; DGX B200 vs 1080 Ti / GP100): per-policy
  mean-cost difference median 0.003-0.046 hs, 90th percentile 0.03-0.75 hs (largest on main's simulator, costs ~14 hs),
  mean shift within +-0.024 hs; method-level rank agreement 0.87-0.99. A12 + cross-check COMPLETE.
- 10:05 Correction: IEX is NOT a calibration placebo. Its median eta is 1 per family, but one of its 12 QR-R training
  stocks (BRACE's training family) has eta 0.07 (one QR stock 0.9), and the hardware replication shows BRACE on IEX
  moves only ~0.02 hs between DGX and cluster training, so IEX's Q2/Q3 gain (0.11-0.15 hs) is not retraining noise;
  plausibly that one recalibrated stock. Fixed in PAPER_POSITIONING.md, PAPER_ABSTRACT_ALIGNMENT.md, presentation
  backup B (recompiled). A12 and its DGX-vs-cluster replication are complete; DGX free; watcher stopped; pull loop ended.
- 10:40 Talk revision 2 (presentation/, author's request: strong results prominent, weaker ones minimal but present):
  main slides 9-15 favourable (impact; fill calibration; tail insurance on 12 simulator stress sets via new
  fig_adversary_sim; replication across venues + hardware; protocol injected + natural via fig_rank with only TWAP-LO
  and AC labelled; policy strengths; adversary insight), a 30-s scope slide, backups A-E (registered verdicts, Q1-Q6,
  adversary on real flow, BRACE's real-flow rank + rank agreement, limitations). Accuracy fixes: slide 9 convexity
  wording, slide 15 'BRACE's adversary is the plausible one' removed, 'three venues' -> 'three of four datasets'.
  Script 2,595 words, budgets from word counts at ~130 wpm, total 20:00. main.pdf 22 pages, no overflow.
- 11:30 Talk revision 3 (author: least possible negatives, most achievements): 16 timed slides with favourable results
  only (new 'What BRACE achieved' slide; slide 14 adds CVaR95 below calibrated AC in simulation, -14 / -22 hs, and
  2nd of 63 on tail risk in the unseen agent-based simulator); Scope and Insight slides moved to backups E and F;
  one footnote on slide 11 keeps the real-flow caveat. Script 2,559 words, 20:00 at ~130 wpm. main.pdf 22 pages.

## 2026-11-27 — Independent review and amendment A13 (review_A13; exploratory except E5)
- 20:37 `BRACE_v2/review_A13/PLAN.md` written and hashed (PLAN.sha256) before any A13 evaluation and before any IEX
  day after 2026-06-12 was read: E1 risk-matched urgency frontier, E2 trajectories / clones / effective urgency, E3
  adversary-direction control (training), E4 replay with persistent impact and a deeper book, E5 confirmatory test on
  107 fresh IEX days (2026-06-15..11-13), E6 PPO budget x10, E7 statistical re-analysis, E8 simulator-replay agreement.
  Single-author registration (co-author not signed). Outputs only in review_A13; study folders read, never written,
  except the provenance step below.
- 20:37 Provenance: sha256 manifest + tarball of src/scripts/configs/tests/tools/docs as run
  (review_A13/provenance, tarball sha256 686b75df8bc4...); git repository for code and docs (commit 8d5eac7 = that
  snapshot; 425a574 = `code_version()` fix: it hashed ROOT/src under the results root, where src is empty, so every
  DGX / A11 / A12 training record stored src-e3b0c44298; it now hashes CODE_ROOT and marks a dirty tree); cluster venv
  frozen (review_A13/provenance/pip_freeze_cluster_venv.txt; DGX: torch 2.7.1+cu128 per the run registry).
- 20:49 DGX login works again (refused since 21 Nov); A13 E3/E6 trainings run there (B200, torch 2.7.1), the same
  hardware class as the stored runs; cluster gpuq was reserved until 07:13 next day.
- 2026-11-28 04:10 A13 results (review_A13/RESULTS.md): E5 confirmatory on 107 fresh IEX days: C1 supported (plain
  policy CVaR95 -3.58 hs vs TWAP), C2 not supported (+0.32 hs above the AC urgency frontier). E1: every BRACE policy
  above the classical schedule frontier (plain +0.21 hs [+0.08, +0.33]; dominated by AC kappaT=3). E3: the adversary's
  direction matters (random direction of equal norm: no effect). E4 (interim): with a deeper book the tail advantage
  over TWAP reverses. Cluster SLURM controller stopped launching jobs ~23:20 (admins); E5 and E2 clones run on the DGX.
