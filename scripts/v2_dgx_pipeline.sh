#!/bin/bash
# BRACE v2 on the DGX (one MIG slice or one B200), started by v2_dgx_job.sh. Hybrid with the cluster: calibration
# steps A (residual, boot0, mdqr, knn_abm_occ) run on the cluster GPU and arrive here through v2_sync.sh; this side
# runs steps B, the assembly (training / evaluation simulators, prior, per-day tables), the realism / impact jobs,
# all training and all evaluation. Resumable everywhere (cached fits, run registry). Done marker:
# ~/brace_dgx/v2/run/logs/V2_DGX_DONE (checked by the job script and by v2_sync.sh at that same path).
set -u
V=$HOME/brace_dgx/v2
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
PY=$BRACE_PY
L=$V/run/logs; mkdir -p "$L"
say() { echo "$(date '+%F %T') $*" | tee -a "$L/dgx_v2.log"; }
cd "$V/code" || exit 1
GPU=${CUDA_VISIBLE_DEVICES:-0}
nvidia-smi -L > "$L/dgx_hardware.txt" 2>&1
K=${K:-5}
calib() { $PY -u scripts/calibrate.py "$@" 2>&1 | grep --line-buffered -v Warning; }
FITS=$V/run/data/processed/fits
# 1. calibration steps B (boot1 waits for residual.pt from the cluster)
if [ ! -f "$L/V2_CALIB_B_DONE" ]; then
  say "calibration steps B start"
  # one process: the job has 48 GB (4 GB per CPU) and one calibration process peaks near 38 GB while reading events
  calib step:residual_unbounded step:residual_notrade step:generative step:hawkes step:boot1 >> "$L/dgx_calib_b.out"
  for st in residual_unbounded residual_notrade generative hawkes boot1; do [ -f "$FITS/$st.pt" ] || { say "step $st missing"; exit 1; }; done
  touch "$L/V2_CALIB_B_DONE"; say "calibration steps B done"
fi
# 2. wait for steps A from the cluster, then assemble
have_a() { for s in residual boot0 mdqr knn_abm_occ; do [ -f "$FITS/$s.pt" ] || return 1; done; }
until have_a; do sleep 60; done
if [ ! -f "$L/V2_CALIB_DONE" ]; then
  say "assembly start"
  { calib train && calib val test hivol eval:oot && $PY -u -c "
import sys; sys.path.insert(0, 'src')
from brace.utils.common import load_config
from brace.exp.sim_experiments import fit_prior_job
print(fit_prior_job(load_config()))" && $PY -u scripts/v2_day_tables.py; } >> "$L/dgx_assemble.out" 2>&1 || { say "assembly failed"; exit 1; }
  grep -q V2_DAY_TABLES_DONE "$L/dgx_assemble.out" || { say "day tables missing"; exit 1; }
  touch "$L/V2_CALIB_DONE"; say "assembly done"
fi
# 3. job lists: training, then the realism / impact jobs, then evaluation
[ -f "$L/jobs_v2_ev_dgx.jsonl" ] || $PY -m brace.exp.v2 lists >> "$L/dgx_v2.log" 2>&1
run() { say "list $1 start ($2 processes)"; $PY -u scripts/run_jobs.py "$L/jobs_v2_$1.jsonl" --gpus "$GPU" --per-gpu "$2" >> "$L/dgx_runner_$1.out" 2>&1; say "list $1 done"; }
run t1 "$K"; run t2 "$K"; touch "$L/V2_DGX_TRAIN_DONE"
run sp 1                                # realism / impact jobs read every event file: alone, for memory
run ev_dgx "$K"
# extra-market simulators are built on the cluster and pushed here by v2_sync.sh
for m in untouched iex chix crypto; do until ls "$V/run/data/processed/sim_params_${m}_test.pt" >/dev/null 2>&1; do sleep 120; done; done
run ev_cl "$K"
touch "$L/V2_DGX_DONE"; say "V2_DGX_DONE"
