#!/bin/bash
# Amendment A11 (configs/v2_prereg.yaml) on one DGX QoS slot (up to 2 GPUs per job). Work happens inside each dataset's
# study root ~/brace_dgx/a11/roots/<ds>, once the cluster has pushed its books and config (marker roots/<ds>/READY).
# Lists per dataset: d (data, CPU) -> c1 (cached fits) -> c2 (assembly; writes the evaluation lists) -> tA -> tB -> tC
# (training) -> ev (simulator sets) -> evx (Nasdaq-trained policies) -> fd (fill diagnostics). Claims in
# roots/<ds>/logs/claims share the jobs between several slot jobs; every list ends with a barrier across runners.
# Roles (ROLE; P / PD = processes per GPU for training-evaluation / data):
#   main : 2 full B200s (or 2 medium slices when the full QoS is taken): every list, the three datasets in parallel
#   help : 2 medium slices next to a main job: waits for each dataset's calibration, then training and evaluation
#   lite : 2 small slices (45 GB host memory): first data + calibration one dataset at a time with few processes
#          (chix, iex, nas40), then training and evaluation without the long evolution / hybrid / ensemble trainings
#          (heavy regex; those stay on the big GPUs)
# A dataset stops in a job if its data or calibration is incomplete (another slot job or a look by hand finishes it).
# Submit (DGX login node, from ~/brace_dgx/a11/code), e.g.
#   sbatch -J brace-a11 --comment=main -p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:2 -c 24 --mem=180G \
#          -t 3-00:00:00 -o ~/brace_dgx/a11/logs/%x_%j.out --export=ALL,ROLE=main,P=4,PD=3 scripts/a11_dgx_job.sh
V=$HOME/brace_dgx/a11
export PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
G=${CUDA_VISIBLE_DEVICES:-0}; G1=${G%%,*}
P=${P:-4}; PD=${PD:-3}; ROLE=${ROLE:-main}; DSL=${DSL:-"chix iex nas40"}
HEAVY='^(es|ppo_es|ac_cem|cma|cem|ga|ars|snes|a4|a4_es|brace_es|stack_dr|ens_[a-z0-9_]+|ppo_(cma|cem|ga|ars|snes)|a2c_(es|cma|cem|ga|ars|snes)|dqn_(es|cma|cem|ga|ars|snes)|ac_(es|cma|ga))@'
mkdir -p $V/logs
say() { echo "$(date "+%F %T") [a11 $ROLE $SLURM_JOB_ID] $*" | tee -a $V/logs/dgx_a11.log; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a11_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a11_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && say "MPS on, GPUs $G, cpus $SLURM_CPUS_PER_TASK, P=$P PD=$PD per GPU, datasets: $DSL"
cd $V/code || exit 1

status() { $BRACE_PY scripts/a11_list_status.py $1; }

run_list() {   # run_list <ds> <list> <gpus> <per-gpu> [extra run_jobs args]; returns 0 if the list is complete
  local ds=$1 l=$2 gpus=$3 n=$4; shift 4
  local R=$V/roots/$ds L=$V/roots/$ds/logs
  [ -f $L/jobs_a11_$l.jsonl ] || { say "$ds: list $l missing"; return 1; }
  BRACE_ROOT=$R status $L/jobs_a11_$l.jsonl > /dev/null && return 0
  say "$ds: list $l start ($n per GPU on $gpus)"
  BRACE_ROOT=$R A11_BOOKS=$V/books/$ds $BRACE_PY -u scripts/run_jobs.py $L/jobs_a11_$l.jsonl --gpus "$gpus" --per-gpu $n "$@" >> $L/dgx_a11_${l}.out 2>&1
  local st ok
  st=$(BRACE_ROOT=$R status $L/jobs_a11_$l.jsonl); ok=$?
  say "$ds: list $l end: $st"
  return $ok
}

prepare() {    # lists and Nasdaq-trained policy links of a dataset (once)
  local ds=$1 R=$V/roots/$1 L=$V/roots/$1/logs
  [ -f $L/jobs_a11_tA.jsonl ] || BRACE_ROOT=$R $BRACE_PY -u -m brace.exp.a11 lists_pre >> $L/dgx_a11_lists.out 2>&1
  [ -f $L/A11_NAS_LINKED ] || { BRACE_ROOT=$R $BRACE_PY -u -m brace.exp.a11 link_nas $HOME/brace_dgx/v2/run/checkpoints/policies >> $L/dgx_a11_lists.out 2>&1 && touch $L/A11_NAS_LINKED; }
}

calibrate() {  # calibrate <ds> <data processes per GPU> <GPUs for the two cached-fit jobs>; marker A11_CALIB_DONE
  local ds=$1 dn=$2 cg=$3 L=$V/roots/$1/logs
  run_list $ds d "$G" $dn || { say "$ds: data incomplete"; return 1; }
  touch $L/A11_DATA_DONE
  run_list $ds c1 "$cg" 1 || { say "$ds: calibration fits incomplete"; return 1; }
  run_list $ds c2 "$G1" 1 || { say "$ds: calibration assembly incomplete"; return 1; }
  touch $L/A11_CALIB_DONE
}

train_eval() { # train_eval <ds> [extra run_jobs args for the training lists]
  local ds=$1 R=$V/roots/$1 L=$V/roots/$1/logs l all=0; shift
  for l in tA tB tC; do run_list $ds $l "$G" $P "$@" || all=1; done
  [ $all = 0 ] && touch $L/A11_TRAIN_DONE
  all=0
  for l in ev evx fd; do run_list $ds $l "$G" $P || all=1; done
  [ $all = 0 ] && [ -f $L/A11_TRAIN_DONE ] && touch $L/A11_DGX_DONE
  say "$ds: training and evaluation lists ended"
}

pipeline() {   # main / help: one dataset end to end
  local ds=$1 L=$V/roots/$1/logs
  until [ -f $V/roots/$ds/READY ]; do sleep 120; done
  prepare $ds
  if [ $ROLE = main ]; then
    [ -f $L/A11_CALIB_DONE ] || calibrate $ds $PD "$G" || return 1
  else
    until [ -f $L/A11_CALIB_DONE ]; do sleep 120; done
  fi
  train_eval $ds
}

if [ $ROLE = lite ]; then
  for ds in $DSL; do                     # data + calibration, one dataset at a time (45 GB of host memory)
    [ -f $V/roots/$ds/READY ] || continue
    prepare $ds
    [ -f $V/roots/$ds/logs/A11_CALIB_DONE ] || calibrate $ds $PD "$G1"
  done
  for ds in $DSL; do
    if [ -f $V/roots/$ds/logs/A11_CALIB_DONE ]; then
      train_eval $ds --heavy-regex "$HEAVY" --heavy-gpus none &
    fi
  done
  wait
else
  for ds in $DSL; do pipeline $ds & done
  wait
fi
echo quit | nvidia-cuda-mps-control
touch $V/logs/A11_JOB_DONE_$SLURM_JOB_ID
say "job ends"
