#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 12:00:00
# A13 analysis script on a CPU node: sbatch ... py.sbatch SCRIPT.py [ARGS]
F=/wd/users/s24124/BRACE_v2/full_implementation; A=/wd/users/s24124/BRACE_v2/review_A13
export PYTHONPATH=$F/src:$A/scripts CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') $*"
/wd/users/s24124/BRACE/.venv/bin/python -u "$@"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
