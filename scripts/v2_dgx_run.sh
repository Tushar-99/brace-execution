#!/bin/bash
# BRACE v2 on one DGX B200 with CUDA MPS (kernels of all processes share the GPU). Started inside the B200 job by
# v2_dgx_job.sh. Lists: t1 (training), t2 (evolution corrections on t1 policies), ev_dgx (evaluation). Resumable:
# finished jobs are skipped through the run registry. Done marker: ~/brace_dgx/v2/run/logs/V2_DGX_DONE (the same
# path the job script and the cluster sync check).
set -u
V=$HOME/brace_dgx/v2
J=${SLURM_JOB_ID:-x}
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_v2_mps_$J/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_v2_mps_$J/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
say() { echo "$(date '+%F %T') $*" | tee -a "$V/run/logs/dgx_v2.log"; }
nvidia-cuda-mps-control -d && say "MPS server started for job $J (GPU ${CUDA_VISIBLE_DEVICES:-?})"
trap 'echo quit | nvidia-cuda-mps-control; say "MPS server stopped"' EXIT
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
cd "$V/code" || exit 1
K=${K:-14}
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader > "$V/run/logs/dgx_hardware.txt"
for L in t1 t2 ev_dgx; do
  say "list $L start ($K processes)"
  $BRACE_PY -u scripts/run_jobs.py "$V/run/logs/jobs_v2_$L.jsonl" --gpus 0 --per-gpu "$K" >> "$V/run/logs/dgx_runner_$L.out" 2>&1
  say "list $L done: $(grep -c ' ERR\| failed' "$V/run/logs/dgx_runner_$L.out" || true) error lines"
  [ "$L" = t2 ] && touch "$V/run/logs/V2_DGX_TRAIN_DONE"
done
touch "$V/run/logs/V2_DGX_DONE"
say "V2_DGX_DONE"
