#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 4-00:00:00
# v3 L9 CPU training (PLAN_V3_amend5.md): sbatch -p lowpr -J v3eqb -o <log> train_cpu.sbatch SEED
V=/wd/users/s24124/brace_v3/code
export BRACE_ROOT=/wd/users/s24124/brace_v3/roots/cpu_main PYTHONPATH=$V/src BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" \
       TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $V/scripts/v3 || exit 1
echo "$(hostname) $(date '+%F %T') commit=$(git -C $V rev-parse --short HEAD) root=$BRACE_ROOT train_v3.py eqb $1"
/wd/users/s24124/BRACE/.venv/bin/python -u train_v3.py eqb "$1"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
