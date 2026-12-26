#!/bin/bash
#SBATCH -J n25_calib
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 08:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_calib2_%j.out
# Nasdaq 2025 study, rest of the calibration in three parallel parts (N25_PART = a | b | c), all cached:
#   a: Hawkes step, assemble the training simulators, test-day and validation-day simulators
#   b: out-of-time simulators          c: high-volatility simulators, then the behaviour prior
# b and c wait for a's sim_params_train.pt.
cd /wd/users/s24124/BRACE || exit 1
set -o pipefail
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src
[ -n "$N25_GPU" ] && export CUDA_VISIBLE_DEVICES=$N25_GPU
PY=.venv/bin/python
D=$BRACE_ROOT/data/processed
echo "calib2 part=$N25_PART $(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES"
run() { $PY -u scripts/calibrate.py "$@" 2>&1 | grep --line-buffered -v Warning; }
case $N25_PART in
a) run step:hawkes || exit 1; run train || exit 1; [ -f $D/sim_params_train.pt ] || exit 1; run test val || exit 1 ;;
b) until [ -f $D/sim_params_train.pt ]; do sleep 30; done; sleep 20; run eval:oot || exit 1 ;;
c) until [ -f $D/sim_params_train.pt ]; do sleep 30; done; sleep 20; run hivol || exit 1
   $PY -u -c "
from brace.utils.common import load_config
from brace.exp.sim_experiments import fit_prior_job
print(fit_prior_job(load_config()))" 2>&1 | grep --line-buffered -v Warning || exit 1 ;;
esac
echo "N25_CALIB2_${N25_PART}_DONE $(date '+%F %T')"
