#!/bin/bash
# v2 extension runner (amendment A6): the extension lists inside a running DGX job $JOB (joins its MPS server when it
# has one). Order: t3a (no dependencies), t3b (gated on V2_DGX_TRAIN_DONE: bases from t1), t3c (seed ensembles of t3b),
# ev3 (gated on V2_EVAL_READY), ev3m (gated on V2_MARKETS_READY). Atomic claims: shares the lists with every runner.
V=$HOME/brace_dgx/v2; J=${JOB:?}
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
[ -d /tmp/brace_mps_$J/pipe ] && export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_$J/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_$J/log
L=$V/run/logs; G=${GPUS:-$CUDA_VISIBLE_DEVICES}; P=${PER:-2}
say() { echo "$(date "+%F %T") [ext $J] $*" | tee -a $L/dgx_v2.log; }
cd $V/code || exit 1
say "extension runner on GPUs $G, $P per GPU"
for l in t3a t3b t3c ev3 ev3m; do
  say "list $l start"
  $BRACE_PY -u scripts/run_jobs.py $L/jobs_v2_$l.jsonl --gpus "$G" --per-gpu $P >> $L/dgx_ext_${J}_runner_$l.out 2>&1
  say "list $l done (exit $?)"
done
