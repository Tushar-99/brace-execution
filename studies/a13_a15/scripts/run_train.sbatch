#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH -t 2-00:00:00
# A13 GPU training job (E3, E6).  sbatch -p gpuq -x "n[70,72]" -J a13t -o <log> run_train.sbatch ARM SEED [ARM SEED ...]
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_v2/review_A13
export BRACE_ROOT=$A/roots/train PYTHONPATH=$F/src:$A/scripts TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES $*"; nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm --format=csv,noheader
rc=0
while [ $# -ge 2 ]; do
  /wd/users/s24124/BRACE/.venv/bin/python -u train_job.py "$1" "$2" || rc=$?
  shift 2
done
echo "$(date '+%F %T') exit $rc"; exit $rc
