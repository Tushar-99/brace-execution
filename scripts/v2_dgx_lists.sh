#!/bin/bash
# Runs the job lists given as arguments, one after another, inside a running DGX job $JOB (joins its CUDA MPS server
# when it has one), $PER processes per GPU. Fills capacity of a job whose own runner waits on a gate (2026-11-18: the
# 9315 helper waits for the gated sp list). Claims are atomic (run/logs/claims), so it shares every list safely with
# the other runners; gated lists (<list>.jsonl.wait) wait for their marker inside run_jobs.py.
# MPS=own starts a private MPS daemon for this runner (use when the job's own daemon is gone or shutting down).
# Usage (on the DGX login node): [MPS=own] JOB=9315 NAME=fill PER=2 GPUS=0,1 srun --jobid=9315 --overlap -n1 bash v2_dgx_lists.sh t3a t3b
V=$HOME/brace_dgx/v2; J=${JOB:?}; NAME=${NAME:-extra}
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
L=$V/run/logs; G=${GPUS:-$CUDA_VISIBLE_DEVICES}; P=${PER:-2}
say() { echo "$(date "+%F %T") [$NAME $J] $*" | tee -a $L/dgx_v2.log; }
if [ "${MPS:-join}" = own ]; then
  # 2026-11-19: the job's own MPS daemon was told to quit when its helper script finished (EXIT trap) and refuses new
  # clients (CUDA error 805) -> this runner starts a private daemon of its own and stops it when its lists are done
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_${J}_$NAME/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_${J}_$NAME/log
  mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  nvidia-cuda-mps-control -d && say "own MPS daemon on ($CUDA_MPS_PIPE_DIRECTORY)"
  trap "echo quit | nvidia-cuda-mps-control" EXIT
elif [ "${MPS#join:}" != "$MPS" ]; then       # MPS=join:<NAME>: the private daemon of runner <NAME> of this job
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_${J}_${MPS#join:}/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_${J}_${MPS#join:}/log
elif [ -d /tmp/brace_mps_$J/pipe ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_$J/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_$J/log
fi
cd $V/code || exit 1
say "runner on GPUs $G, $P per GPU, lists: $*"
for l in "$@"; do
  say "list $l start"
  $BRACE_PY -u scripts/run_jobs.py $L/jobs_v2_$l.jsonl --gpus "$G" --per-gpu $P >> $L/dgx_${NAME}_${J}_runner_$l.out 2>&1
  say "list $l done (exit $?)"
done
