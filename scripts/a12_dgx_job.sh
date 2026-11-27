#!/bin/bash
# Amendment A12 (configs/v2_prereg.yaml) on one DGX QoS slot (up to 2 GPUs per job). Work happens inside each
# fill-calibrated study root ~/brace_dgx/a12/roots/<ds> once the cluster has pushed its config, lists and replay probe
# targets (marker roots/<ds>/READY). Lists per dataset (brace.exp.a12): f (eta fits of the training families) -> g
# (fill_eta.json, checks, behaviour prior and kappa range; marker A12_CALIB_DONE) -> tA -> tB -> tC (training) -> ev
# (simulator sets) -> fd (fills); next to the training the main role runs f2 (fits of the unseen families) -> g2
# (fill_eta.json of every family, evaluation lists); ev waits for those lists. Claims in roots/<ds>/logs/claims share the jobs between slot jobs; lists end with a barrier.
# Roles (ROLE; P = processes per GPU and dataset):
#   main / help : every list, the datasets in parallel (calibration lists shared through the claims)
#   lite : the same, but leaves the heavy evolution / hybrid / ensemble trainings to the big GPUs (45 GB host memory)
# Submit (DGX login node, from ~/brace_dgx/a12/code): see scripts/a12_watch.sh
V=$HOME/brace_dgx/a12
export PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
G=${CUDA_VISIBLE_DEVICES:-0}; G1=${G%%,*}
P=${P:-4}; ROLE=${ROLE:-main}; DSL=${DSL:-"main nas40 chix iex"}
HEAVY='^(es|ppo_es|ac_cem|cma|cem|ga|ars|snes|a4|a4_es|brace_es|stack_dr|ens_[a-z0-9_]+|ppo_(cma|cem|ga|ars|snes)|a2c_(es|cma|cem|ga|ars|snes)|dqn_(es|cma|cem|ga|ars|snes)|ac_(es|cma|ga))@'
mkdir -p $V/logs
say() { echo "$(date "+%F %T") [a12 $ROLE $SLURM_JOB_ID] $*" | tee -a $V/logs/dgx_a12.log; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a12_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a12_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && say "MPS on, GPUs $G, cpus $SLURM_CPUS_PER_TASK, P=$P per GPU and dataset, datasets: $DSL"
cd $V/code || exit 1

status() { $BRACE_PY scripts/a11_list_status.py $1; }

run_list() {   # run_list <ds> <list> <gpus> <per-gpu> [extra run_jobs args]; returns 0 if the list is complete
  local ds=$1 l=$2 gpus=$3 n=$4; shift 4
  local R=$V/roots/$ds L=$V/roots/$ds/logs
  [ -f $L/jobs_a12_$l.jsonl ] || { say "$ds: list $l missing"; return 1; }
  BRACE_ROOT=$R status $L/jobs_a12_$l.jsonl > /dev/null && return 0
  say "$ds: list $l start ($n per GPU on $gpus)"
  BRACE_ROOT=$R $BRACE_PY -u scripts/run_jobs.py $L/jobs_a12_$l.jsonl --gpus "$gpus" --per-gpu $n "$@" >> $L/dgx_a12_${l}.out 2>&1
  local st ok
  st=$(BRACE_ROOT=$R status $L/jobs_a12_$l.jsonl); ok=$?
  say "$ds: list $l end: $st"
  return $ok
}

calibrate() {  # eta fits of the training families and the assembly; marker A12_CALIB_DONE
  local ds=$1 L=$V/roots/$1/logs
  run_list $ds f "$G" 3 || { say "$ds: fits incomplete"; return 1; }
  run_list $ds g "$G1" 1 || { say "$ds: assembly incomplete"; return 1; }
  touch $L/A12_CALIB_DONE
}

calibrate_rest() {  # fits of the unseen families, then fill_eta.json of every family and the evaluation lists
  local ds=$1
  run_list $ds f2 "$G" 2 || { say "$ds: unseen-family fits incomplete"; return 1; }
  run_list $ds g2 "$G1" 1 || { say "$ds: final assembly incomplete"; return 1; }
}

train_eval() { # train_eval <ds> [extra run_jobs args for the training lists]
  local ds=$1 L=$V/roots/$1/logs l all=0; shift
  for l in tA tB tC; do run_list $ds $l "$G" $P "$@" || all=1; done
  [ $all = 0 ] && touch $L/A12_TRAIN_DONE
  all=0
  until [ -f $L/jobs_a12_ev.jsonl ] && [ -f $L/jobs_a12_fd.jsonl ]; do sleep 60; done
  for l in ev fd; do run_list $ds $l "$G" $P || all=1; done
  [ $all = 0 ] && [ -f $L/A12_TRAIN_DONE ] && touch $L/A12_DGX_DONE
  say "$ds: training and evaluation lists ended"
}

pipeline() {
  local ds=$1 L=$V/roots/$1/logs
  until [ -f $V/roots/$ds/READY ]; do sleep 60; done
  # every role joins the fits (claims share the jobs); a runner that finds a list complete moves on at once
  [ -f $L/A12_CALIB_DONE ] || calibrate $ds || { until [ -f $L/A12_CALIB_DONE ]; do sleep 60; done; }
  [ -f $L/jobs_a12_ev.jsonl ] || calibrate_rest $ds &
  if [ $ROLE = lite ]; then train_eval $ds --heavy-regex "$HEAVY" --heavy-gpus none; else train_eval $ds; fi
}

for ds in $DSL; do pipeline $ds & done
wait
echo quit | nvidia-cuda-mps-control
touch $V/logs/A12_JOB_DONE_$SLURM_JOB_ID
say "job ends"
