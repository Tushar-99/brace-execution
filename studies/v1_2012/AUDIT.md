# BRACE — implementation and run audit

What was executed, what changed while running it, and what a reader of the results needs to know.
Design deviations from the PDF (data, scale, simulator substitutes) are listed separately in
[`docs/deviations.md`](docs/deviations.md); this file covers completeness and the run itself.

## 1. Completeness (run finished 2026-11-11)

| Stage | PDF experiments | Status |
|---|---|---|
| Data, calibration, prior | 5B, 7.3 | Done (2026-11-10 morning) |
| Simulator experiments | E0, E1, E2, E3 | Done: QR recovery, DDQN-in-QR reproduction, fidelity, impact band, 14-configuration adversary grid |
| Training | E0, E4–E13 | **182 / 182 unique runs** (the plan lists `a11@qrr_s0` twice: E4/E5 and QR-R oracle) |
| Evaluation | E4, E5 (8 test families), E6 (5 artifact sets), E8, E9 (5 axes), E12, E13 (8 perturbations) | **1262 / 1262** (set, policy) outputs in `results/episodes/` |
| Special analyses | E0 DDQN, E6 prior divergence, E7 traces, E12 Sobol, E13 post-hoc adversaries (10), E14 scaling, E15 replay, F23–F25 | 19 / 19 jobs |
| Report | F1–F26, T1–T17, claims → evidence | All 25 figure and 16 table entries build (`results/report_status.json`; F16–17 and T05–06 are combined); summary in [`REPORT.md`](REPORT.md) |
| Unit tests | 7.5 | 8 / 8 pass (`python -m pytest -q tests`) |

The 42 runs that an earlier session had deferred for time (second seeds of E6/E7/E8, E12 sensitivity
settings; list in `logs/deferred_runs_reinstated_2026-11-10.txt`) were reinstated and completed, so
every run of the plan in `src/brace/exp/plan.py` exists.

Not executed (unchanged from `docs/deviations.md`, row 22): AB-A1 (residual as S5 / Transformer) and
AB-A2 (Transformer policy encoder).

## 2. Bugs found and fixed during the run

| File | Problem | Effect before the fix |
|---|---|---|
| `src/brace/policy/ppo.py` | Checkpoint resume restored the RNG state from a GPU tensor (`set_rng_state` needs a CPU ByteTensor) | Every interrupted training run crashed on resume |
| `scripts/run_all.py` (`call`) | Job id parameter named `rid` collided with `e13_posthoc(rid=...)` | Special phase could not start (it had never run before) |
| `src/brace/exp/analysis.py` (E7) | `groupby().agg` over a frame that still held the string `run_id` column (pandas 2) | E7 summary / H4 test failed |
| `src/brace/exp/extras.py` | `train_time` returned `None` | Training-time table reported as "no data" |
| `src/brace/exp/evaluation.py` | A chunk with a missing policy was recorded as done | That policy would never be evaluated |
| `scripts/*driver*.sh`, `resume_all.sh` | `rc=$?` after `$(date)` always printed 0 | Failed phases looked successful |
| `src/brace/exp/extras.py` | `policy_map`, `adversary_map`, `example_paths` (F23–F25 data) wrote no run record | They finished at 01:38, but the cross-host barrier counted them as still running and held the report for 5.5 h; records were then written by hand, from the job logs, for that run |
| `results/limitations.json` | Missing | Table T15 (limitations) was never built; now written from this run's findings |
| `src/brace/sim/models.py` (`RegimeModel._filter`) | Found after the run, in the paper audit: the exact regime filter underflowed (exp(−Λ·dt) with Λ·dt up to ≈4·10³), so its belief was all zeros on ≈25 % of decisions | The E7 log-score comparison was invalid (the switching belief appeared to beat the exact filter). Fixed by factoring out exp(−min_r Λ_r·dt), which cancels in the normalisation; re-run in the follow-up study (§6) |

## 3. Run infrastructure added

The first run stopped at ~16:10 on 2026-11-10 because it was a child process of the VS Code /
Claude Code session, which restarted. Later, processes on the interactive node n65 were SIGKILLed at
12:02, 15:02 and 18:02 (every 3 h at hh:02, compute processes older than ~30 min, other users
affected too), consistent with an administrative rule against long compute on n65. All compute was
therefore moved to SLURM (`gpuq`):

| Script | Role |
|---|---|
| `scripts/slurm_driver.sh` | Main driver: training → evaluation → special → report |
| `scripts/slurm_worker.sh`, `scripts/slurm_eval_worker.sh` | Extra GPU workers sharing the same queues |
| `scripts/slurm_finish.sh` | Special analyses + report (driver or helper mode) |
| `scripts/launch_driver_step.sh`, `scripts/launch_early_eval.sh` | Run the driver / an early evaluation pass as a step inside an existing allocation |
| `scripts/gpu_status.sh` | GPU load, temperature, fan and BRACE jobs on every node in use |
| `scripts/resume_train.py` | Remaining training runs in priority order |

`scripts/run_jobs.py` gained: a host name in each claim, a cross-host barrier (a phase waits for jobs
other hosts still run), one automatic retry, and per-host placement rules (`logs/runner_policy.json`)
that keep slow jobs off throttled GPUs. Evaluation gained atomic per-policy writes, a per-policy
re-check (so several hosts can share a set), finer chunks for the KNN market, one chunk per policy
for the κ grid, and a completeness check before the special phase (`ensure_eval_complete` in
`scripts/run_all.py`), which waits for all 1262 outputs, re-validates them and evaluates any gap.

## 4. Caveats for interpreting results

1. **KNN held-out market is cap-bound.** Every KNN evaluation runs to the per-epoch event cap
   (99.9th percentile of training events per epoch, PDF 7.3.1); about 19 % of env-epochs overflow and
   have their clock jumped to the epoch end. This is a property of the KNN resampling simulator as
   implemented (fast historical inter-event times), not of the policies; it affects how realistic the
   KNN family is as a held-out market.
2. **Common random numbers across GPU models.** Episode draws (horizon, size, κ) are generated on the
   CPU and the simulator's random streams are seeded per evaluation set, so CRN holds exactly on one
   GPU model. Evaluations ran on GTX 1080 Ti (sm_61) and Quadro GP100 (sm_60); floating-point
   differences between them can make individual simulated paths diverge, so CRN across those two
   models is approximate.
3. **Scale.** 3 seeds (2 for ablations), 20 PPO iterations, 1024–2048 evaluation episodes, one
   LOBSTER sample day: see `docs/deviations.md` rows 1–4 and 18–21, 27. Confidence intervals are wide.
4. **E3 go/no-go gate.** No adversary configuration was both harmful and plausible (0 of 14). Under
   the PDF's Phase-4 rule the ensemble (A3/A4) becomes the main robustness method and the constrained
   adversary is reported as a negative result; `results/REPORT_numbers.md` reports it that way.

## 5. Hardware notes (for the cluster administrators)

- GPU 0 on **n65** and on **n72**: fan stuck at 0 %, 90 °C, clock throttled to ~140–300 MHz.
- **n70**: GPU 1 fails with "Unable to determine the device handle … Unknown Error"; GPU 0 at 90 °C, fan 0 %.
- Healthy during the run: n69 GPU 1, n71 GPU 1, n72 GPU 1, n76–n78 (Quadro GP100).

## 6. Follow-up study (2026-11-11)

Specified after the paper audit in `configs/followup_prereg.yaml` (FU1–FU6), written before any follow-up run; code in
`src/brace/exp/followup.py` and `followup_analysis.py`; results in `results/followup/` and `results/episodes/fu*`;
paper version in Table 5 of `research_paper/`, recomputed independently by `research_paper/src/verify_followup.py`
(893 of 893 printed numbers match; the 705 main-study numbers are unchanged).

| Item | Detail |
|---|---|
| Jobs | 79 training runs, 151 + 90 evaluation and analysis jobs; 0 failures. SLURM workers 150577 (n72), 150578 (n69), 150579 (n71), GTX 1080 Ti, 3 jobs per GPU; 12:00–19:33 |
| Hardware amendment | The pre-registration first placed evaluations on the Quadro GP100 nodes. Those GPUs are bound to single cores that other users' CPU jobs held, so the workers never started; before any result existed the text was amended to evaluate on GTX 1080 Ti. The GP100 training-only workers (150580–150582) never ran and were cancelled once training had finished elsewhere |
| Runs on n65 | Three post-hoc attack runs (`posthoc_none_brace@qrr_s0_a0`–`a2`) ran on n65 GPU 1 (GTX 1080 Ti) before follow-up compute was moved off n65; they are kept. Run `a0` reproduces the main study exactly (−0.358 hs) |
| Claims | Cancelling the first workers left claims of unfinished follow-up jobs; they were released by hand. That clean-up also deleted old claims of main-study runs from n72; those runs are complete in the run registry, so nothing was re-run |
| Reproducibility | Every follow-up rerun of a main-study cell reproduces it: all 10 seed-0 post-hoc attacks and all 14 seed-0 adversary configurations match to the printed precision |
| Monitoring | `scripts/fu_watchdog.py` checked for failed jobs, stopped workers, stalls, implausible outputs, failed reproductions, GPU temperature and disk. One alert: `revised_eps1.0_qrr_unbounded_s1` (residual bound b = 8) caused 208 hs of harm. It is a real result: that adversary drives the simulated market into a state where a round trip earns money (−6.4 ticks), the stylised-fact distance rises by 414 % and the likelihood budget is exceeded, so the gate classes it as implausible |
| New finding | The three `ppo_dr@qrr` seeds give identical costs in every episode in 7 of the 9 main evaluation sets and in the post-hoc attack. Checkpoints and training curves differ; the greedy policies nearly coincide. That method has about one effective seed |
| Known overlap | In the detection test the label (cost rise when the flaw is removed) and the cost-gap signal both contain the policy's cost in its training simulator. The follow-up uses independent episodes for the two, which removes shared noise but not this shared term |
