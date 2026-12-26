#!/bin/bash
#SBATCH -J n25_calib
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_calib_%j.out
# Nasdaq 2025 study, step 2: calibrate every simulator family on the training days, then the validation, test,
# high-volatility and out-of-time evaluation simulators, then fit the behaviour prior. Steps are cached
# (data/processed/fits), so the job can be resubmitted after an interruption.
#   sbatch -w n72 --gres=gpu:2 -c 8 --export=ALL,N25_GPU=1 scripts/n25_calibrate.sh
cd /wd/users/s24124/BRACE || exit 1
set -o pipefail
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src
[ -n "$N25_GPU" ] && export CUDA_VISIBLE_DEVICES=$N25_GPU
PY=.venv/bin/python
echo "calibrate $(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used --format=csv,noheader
run() { $PY -u scripts/calibrate.py "$@" 2>&1 | grep --line-buffered -v Warning; }
( run step:residual step:boot0 step:mdqr step:knn_abm_occ ) > $BRACE_ROOT/logs/calib_a.out 2>&1 &
( run step:residual_unbounded step:residual_notrade step:generative step:hawkes step:boot1 ) > $BRACE_ROOT/logs/calib_b.out 2>&1 &
wait
echo "steps done $(date +%T): $(ls $BRACE_ROOT/data/processed/fits 2>/dev/null | tr '\n' ' ')"
run train || exit 1
run val test hivol eval:oot || exit 1
echo "simulators done $(date +%T): $(ls $BRACE_ROOT/data/processed/*.pt | xargs -n1 basename | tr '\n' ' ')"
$PY -u -c "
from brace.utils.common import load_config
from brace.exp.sim_experiments import fit_prior_job
print(fit_prior_job(load_config()))" 2>&1 | grep --line-buffered -v Warning || exit 1
[ -f $BRACE_ROOT/results/prior/kappa_range.json ] || exit 1
echo "N25_CALIB_DONE $(date '+%F %T')"
