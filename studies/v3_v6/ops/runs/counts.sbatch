#!/bin/bash
#SBATCH -p lowpr
#SBATCH -t 0-12:00:00
V=/wd/users/s24124/brace_v3/code; A=/wd/users/s24124/BRACE_v2/review_A13
ROOT=$1; shift
export BRACE_ROOT=$ROOT BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=$V/src:$A/scripts:$V/scripts/v3 \
       TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 A13_OUT=${V%/code}/out A13_TRAIN_CKPT=${V%/code}/trained/links
cd $V/scripts/v3 || exit 1
echo "$(hostname) $(date '+%F %T') job $SLURM_JOB_ID counts-repair UB_OUT=$UB_OUT $*"
/wd/users/s24124/BRACE/.venv/bin/python -u /users/home/s24124/ub_fallback/runs/ub_eval_counts.py "$@"; rc=$?
echo "$(date '+%F %T') exit $rc"; exit $rc
