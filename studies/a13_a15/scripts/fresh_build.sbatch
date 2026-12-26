#!/bin/bash
#SBATCH -N 1
#SBATCH -c 2
#SBATCH -t 12:00:00
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_v2/review_A13
export BRACE_ROOT=$A/roots/fresh/markets/iexfresh PYTHONPATH=$F/src:$A/scripts CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') $*"
/wd/users/s24124/BRACE/.venv/bin/python -u fresh_build.py "$@"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
