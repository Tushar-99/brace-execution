# PLAN_V3 amendment 5 (2026-12-03, 02:40): L9 trainings move from the DGX to the CPU cluster

Written before any L9 (eqb) training ran anywhere. PLAN_V3.md and amendments 1-4 are unchanged, except for where
the L9 trainings of amendment 4 run.

Reason: DGX job D (10521, the 10 eqb trainings) has been queued since 00:33 on 3 Dec. The scheduler's expected start
is 4 Dec 21:27: all jobs have equal priority, another user's job is ahead, and the node's free GPUs are not usable.

Change: the 10 eqb trainings (train_v3.py eqb SEED, seeds 0-9) run on the cluster's CPU nodes (SLURM lowpr,
BRACE_DEVICE=cpu). The code, config, prior, kappa range, seeds and iteration count (215) are unchanged. Root
brace_v3/roots/cpu_main mirrors the DGX root_main:
- configs/base.yaml, v2_prereg.yaml, base_n25_reference.yaml, checkpoints/prior.pt, mdqr_ensemble.pt,
  val_cache_b1.0_std.pt and results/prior/kappa_range.json are md5-identical to the DGX root's;
- data/processed links the v2 cluster data, the same files the DGX root links (65 entries).
CPU and GPU kernels give different random streams for the same seed, so the CPU runs are not bit-identical to what the
DGX would have produced. They are draws from the same training procedure.

One set only: DGX job D is cancelled as soon as all 10 CPU trainings have started, so exactly one set of eqb policies
exists. If a CPU training fails for a technical reason (node failure, out of memory), it is rerun with the same seed
on CPU. If CPU training proves infeasible (the timing of seed 0 projects more than 48 hours per seed), the CPU runs
are cancelled before any finishes, and the DGX job is resubmitted and used instead.

Code changes needed for CPU (train_v3.py only): it passes the device ($BRACE_DEVICE, default cuda) to train_method.
Only when that device is cpu, it also rewrites the "cuda" defaults of the library's device/dev arguments to "cpu" (26
functions, e.g. make_env, asset_indices, build_ac). The library was written for the DGX and its training path relies
on those defaults. On the DGX neither change alters anything.

Evaluation and T14: as in amendment 4, unchanged. The training curves (mean and CVaR per iteration) are reported
beside T14, as amendment 4 asks.
