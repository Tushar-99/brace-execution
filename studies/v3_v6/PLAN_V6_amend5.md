# PLAN v6, amendment 5: benchmark runs on GPUs (gate G3c)

Written 22 Dec 2026 (06:13 IST), after amendments 1-4, before any benchmark run on a GPU. The user asked to use the DGX
B200 to finish the remaining runs earlier. Up to now every benchmark run used CPUs (BRACE_DEVICE=cpu).

## What changes

- The replay of ub_eval.py may run on a GPU (BRACE_DEVICE=cuda; the study's replay code runs on GPUs with CUDA graphs, the
  device the main study's evaluations used). GPUs considered: the cluster's GPU nodes and the DGX B200.
- Gate G3c, checked per GPU type and per task before that GPU runs any of the task's benchmark runs: the evaluator on
  the GPU reproduces stored CPU runs of the same task, draw and setting with the amendment 2 tolerance (G3b): per-order
  cost difference at most 1e-3 hs and holdings difference at most 1e-5, on every order. Checked runs: TWAP, two AC
  schedules (one grid, one continuous), one TWAP + SNES overlay seed with its speed-matched clone, and one learned
  policy of each policy family the GPU will run (Tier A and Tier B policies if the GPU runs those tiers), on one draw.
  If any checked run fails, that GPU type runs none of the task's runs and the runs stay on CPUs.
- Runs given to a GPU are lines that have not started on the cluster; their cluster packs are cancelled first, so no run
  is computed twice. A run is never chosen by comparing devices. If a run exists from both devices anyway, the CPU run is
  kept.
- The device and host of every run are logged (pack logs; out/BENCH/<task>/devices.json lists the runs made on a GPU).
  Outputs made off the cluster are copied back and must pass the integrity scan (ub_integrity.py) before scoring.
- Everything else (tasks, draws, seeds, tiers, metrics, tests B1-B10, Holm correction, readings fixed in advance, the
  amendment 2 flag for statistics within 1e-3 hs of a decision threshold) is unchanged.
