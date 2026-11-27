#!/bin/bash
#SBATCH -J v2-calC
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/calib_assemble_%j.out
# v2 calibration, part 2 (after both step jobs): training simulators, evaluation simulators of every period, the
# behaviour prior and kappa range, then the per-day queue-reactive tables (day randomisation, per-day test sets).
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F
[ -n "$V2_GPU" ] && export CUDA_VISIBLE_DEVICES=$V2_GPU     # pick one GPU of a 2-GPU allocation (n69: GPU 0 has a dead fan)
PY=/wd/users/s24124/BRACE/.venv/bin/python
run() { $PY -I -u scripts/calibrate.py "$@" 2>&1 | grep --line-buffered -v Warning; }
echo "assemble on $(hostname) gpu=$CUDA_VISIBLE_DEVICES $(date '+%F %T')"
run train || exit 1
[ -f data/processed/sim_params_train.pt ] || { echo "train params missing"; exit 1; }
run val test hivol eval:oot || exit 1
$PY -I -u -c "
import sys; sys.path.insert(0, 'src')
from brace.utils.common import load_config
from brace.exp.sim_experiments import fit_prior_job
print(fit_prior_job(load_config()))" 2>&1 | grep --line-buffered -v Warning || exit 1
[ -f results/prior/kappa_range.json ] || exit 1
$PY -I -u scripts/v2_day_tables.py 2>&1 | grep --line-buffered -v Warning || exit 1
echo "V2_CALIB_DONE $(date '+%F %T')"
