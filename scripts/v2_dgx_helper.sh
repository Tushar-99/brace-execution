#!/bin/bash
#SBATCH -J brace-v2-full
#SBATCH -p full-b200
#SBATCH --qos=qos_full
#SBATCH --gres=gpu:nvidia_b200:2
#SBATCH -c 24
#SBATCH --mem=190G
#SBATCH -t 4-00:00:00
#SBATCH -o /home/s24124/brace_dgx/v2/logs_slurm/%x_%j.out
# Extra BRACE v2 runner (2 full B200s, or a MIG slice when submitted with other options) with CUDA MPS. Works through
# the same job lists as every other runner (run_jobs.py claims are atomic in run/logs/claims: each job runs once,
# wherever it was claimed first; lists can be gated on markers, <list>.wait). Order: realism / impact jobs (sp) next to
# training when DO_SP=1; core training t1, t2; extension training t3a, t3b, t3c (amendment A6); core evaluation ev_dgx,
# ev_cl; extension evaluation ev3, ev3m, with the A9 lists (ev5c, ev5g, ev5, ev4) beside them. Writes
# run/logs/V2_ALL_DONE when no job of any list is left.
V=/home/s24124/brace_dgx/v2
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
L=$V/run/logs; N=${SLURM_JOB_NAME:-helper}
say() { echo "$(date "+%F %T") [$N $SLURM_JOB_ID] $*" | tee -a $L/dgx_v2.log; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && say "MPS on, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
trap "echo quit | nvidia-cuda-mps-control" EXIT
nvidia-smi -L
cd $V/code || exit 1
G=$(echo "$CUDA_VISIBLE_DEVICES" | tr -d " "); PT=${PT:-5}; PE=${PE:-6}
run() { say "list $1 start (per gpu $2) $3"; $BRACE_PY -u scripts/run_jobs.py $L/jobs_v2_$1.jsonl --gpus "$G" --per-gpu $2 $3 >> $L/dgx_${N}_runner_$1.out 2>&1; say "list $1 done (exit $?)"; }
left() {   # jobs of every list not yet done
  $BRACE_PY - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from brace.utils.common import run_done, LOGS
from run_jobs import job_rid
n = 0
for l in ("t1", "t2", "t3a", "t3b", "t3c", "sp", "ev_dgx", "ev_cl", "ev3", "ev3m", "ev5c", "ev5g", "ev5", "ev4"):
    if not (LOGS / f"jobs_v2_{l}.jsonl").exists():
        continue
    for line in open(LOGS / f"jobs_v2_{l}.jsonl"):
        if line.strip():
            j = json.loads(line)
            n += not run_done("train" if j["kind"] == "train" else "calls", job_rid(j))
print(n)
PY
}
until [ -f $L/jobs_v2_sp.jsonl ] && [ -f $L/jobs_v2_ev3m.jsonl ]; do sleep 60; done; sleep 30
for pass in 1 2; do
  [ "${DO_SP:-0}" = 1 ] && { run sp 1 --no-barrier & }
  run t1 $PT; run t2 $PT
  run t3a $PT; run t3b $PT; run t3c $PT; wait
  run ev_dgx $PE
  for m in untouched iex chix crypto; do until ls $V/run/data/processed/sim_params_${m}_test.pt >/dev/null 2>&1; do sleep 120; done; done
  run ev_cl $PE
  # amendment A9 (2026-11-19): replay checks -> gate -> replay (ev5) -> forty more stocks (ev4, gated), in parallel
  # with the A6 extension lists; PA processes per GPU for A9, the rest for ev3 / ev3m
  PA=${PA:-3}; PX=$(( PE - PA > 2 ? PE - PA : 2 ))
  ( run ev5c $PA; run ev5g 1; run ev5 $PA; run ev4 $PA ) &
  run ev3 $PX; run ev3m $PX
  wait
  n=$(left); say "pass $pass: $n job(s) left in all lists"
  [ "$n" = 0 ] && { touch $L/V2_ALL_DONE; say "all lists done (V2_ALL_DONE)"; break; }
done
say "helper finished"
