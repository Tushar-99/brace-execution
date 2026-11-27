#!/bin/bash
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/calib_steps_%j.out
# v2 calibration, part 1: the cached neural / Hawkes / KNN fits of the training split. Two of these jobs run at once
# with different STEPS (they share data/processed/fits; the bootstrap steps wait for the residual fit).
#   sbatch -J v2-calA -w n69 --export=ALL,STEPS="step:residual step:boot0 step:mdqr step:knn_abm_occ" scripts/v2_calib_steps.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F
[ -n "$V2_GPU" ] && export CUDA_VISIBLE_DEVICES=$V2_GPU     # pick one GPU of a 2-GPU allocation (n69: GPU 0 has a dead fan)
PY=/wd/users/s24124/BRACE/.venv/bin/python
echo "calib steps [$STEPS] on $(hostname) gpu=$CUDA_VISIBLE_DEVICES $(date '+%F %T')"
nvidia-smi --query-gpu=index,name,temperature.gpu,clocks.sm --format=csv,noheader
$PY -I -u scripts/calibrate.py $STEPS 2>&1 | grep --line-buffered -v Warning || exit 1
echo "V2_CALIB_STEPS_DONE $(date '+%F %T')"
