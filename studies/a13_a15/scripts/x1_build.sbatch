#!/bin/bash
#SBATCH -N 1
#SBATCH -c 2
#SBATCH -t 12:00:00
# X1 (PLAN_X1.md): build sell-side replay windows with fresh_windows.py, then their buy-side mirror.
#   sbatch x1_build.sbatch ROOT SPEC_JSON B BUY_NAME
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_v2/review_A13
ROOT=$1; SPEC=$2; B=$3; BUY=$4
export BRACE_ROOT=$ROOT PYTHONPATH=$F/src:$A/scripts CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
cd $A/scripts || exit 1
PY=/wd/users/s24124/BRACE/.venv/bin/python
NAME=$($PY -c "import json; print(json.load(open('$SPEC'))['name'])")
W=$ROOT/results/replay_windows
echo "$(hostname) $(date '+%F %T') build $NAME B=$B -> mirror $BUY"
[ -s $W/${NAME}_$B.npz ] || $PY -u fresh_windows.py $SPEC $B || exit 1
$PY -u x1_mirror.py $W/${NAME}_$B.npz $W/${BUY}_$B.npz || exit 1
echo "$(date '+%F %T') done"
