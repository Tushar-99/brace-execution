#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
# X2 Part 2 GPU job: sbatch -p gpuq x2_train.sbatch ROOT ARM prior|SEED...
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_v2/review_A13
ROOT=$1; shift
export BRACE_ROOT=$ROOT PYTHONPATH=$F/src:$A/scripts TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES root=$ROOT $*"; nvidia-smi --query-gpu=name --format=csv,noheader
/wd/users/s24124/BRACE/.venv/bin/python -u x2_train.py "$@"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
