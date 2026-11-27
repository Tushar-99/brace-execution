#!/bin/bash
# Amendment A11: extra runners inside a running A11 slot job (same GPUs, same CUDA MPS server, same claims), to raise the
# number of training / evaluation processes per GPU without restarting the job. Started from the DGX login node:
#   setsid nohup srun --jobid=<job> --overlap -n1 -c <cpus> --mem=<mem> bash ~/brace_dgx/a11/code/scripts/a11_boost.sh \
#         <job> <processes per GPU> <all|light> > ~/brace_dgx/a11/logs/boost_<job>.out 2>&1 &
# For every dataset, after its calibration (A11_CALIB_DONE): tA -> tB -> tC -> ev -> evx -> fd, each with the usual
# barrier across runners (dependencies hold). "light" leaves the long evolution / hybrid / ensemble trainings to the
# big GPUs (small slices).
V=$HOME/brace_dgx/a11; JOB=$1; K=$2; MODE=${3:-all}
export PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a11_$JOB/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a11_$JOB/log
G=${CUDA_VISIBLE_DEVICES:-0}
HEAVY='^(es|ppo_es|ac_cem|cma|cem|ga|ars|snes|a4|a4_es|brace_es|stack_dr|ens_[a-z0-9_]+|ppo_(cma|cem|ga|ars|snes)|a2c_(es|cma|cem|ga|ars|snes)|dqn_(es|cma|cem|ga|ars|snes)|ac_(es|cma|ga))@'
say() { echo "$(date "+%F %T") [a11 boost $JOB] $*" | tee -a $V/logs/dgx_a11.log; }
cd $V/code || exit 1
say "booster on GPUs $G: $K more processes per GPU ($MODE)"
boost() {
  local ds=$1 R=$V/roots/$1 L=$V/roots/$1/logs l hx=()
  until [ -f $L/A11_CALIB_DONE ]; do sleep 60; done
  for l in tA tB tC ev evx fd; do
    hx=()
    [ $MODE = light ] && case $l in tA|tB|tC) hx=(--heavy-regex "$HEAVY" --heavy-gpus none);; esac
    BRACE_ROOT=$R $BRACE_PY scripts/a11_list_status.py $L/jobs_a11_$l.jsonl > /dev/null && continue
    BRACE_ROOT=$R $BRACE_PY -u scripts/run_jobs.py $L/jobs_a11_$l.jsonl --gpus "$G" --per-gpu $K "${hx[@]}" >> $L/dgx_a11_boost_${JOB}_$l.out 2>&1
  done
  say "$ds: booster lists ended"
}
for ds in chix iex nas40; do boost $ds & done
wait
say "booster ends"
