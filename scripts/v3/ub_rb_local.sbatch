#!/bin/bash
#SBATCH -N 1
#SBATCH -t 12:00:00
# PLAN_V6 amendment 4: rebuild + compare one deep book in node-local memory (/dev/shm), then copy the book to the shared
# folder (ub_rebuild_cmp.py with UB_WORK). The copy is checked afterwards from another node (ub_verify_copy.py).
#   sbatch -c C -w n174 ub_rb_local.sbatch KEY ASSET ROOT
V=/wd/users/s24124/brace_v3/code
A=/wd/users/s24124/BRACE_v2/review_A13
KEY=$1; ASSET=$2; ROOT=$3
export UB_WORK=/dev/shm/ub_rb_${SLURM_JOB_ID}_${KEY}_${ASSET}
cleanup() { rm -rf "$UB_WORK"; }
trap cleanup EXIT TERM INT
export BRACE_ROOT=$ROOT PYTHONPATH=$V/src:$A/scripts:$V/scripts/v3 BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" \
       OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} A13_OUT=/wd/users/s24124/brace_v3/out
echo "$(hostname) $(date '+%F %T') commit=$(git -C $V rev-parse --short HEAD) UB_WORK=$UB_WORK key=$KEY asset=$ASSET root=$ROOT"
df -h /dev/shm | tail -1; free -g | head -2
cd $V/scripts/v3
/wd/users/s24124/BRACE/.venv/bin/python -u ub_rebuild_cmp.py "$KEY" "$ASSET"; rc=$?
echo "$(date '+%F %T') exit $rc"; exit $rc
