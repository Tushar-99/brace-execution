#!/bin/bash
#SBATCH -N 1
#SBATCH -c 2
#SBATCH -t 1-00:00:00
# v3 CPU job: sbatch -p lowpr,week -x <list> -J v3x -o <log> v3.sbatch ROOT SCRIPT ARGS...
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}/code
A=/wd/users/s24124/BRACE_v2/review_A13
ROOT=$1; shift
export BRACE_ROOT=$ROOT PYTHONPATH=$V/src:$A/scripts:$V/scripts/v3${BRACE_EXTRA_PYTHONPATH:+:$BRACE_EXTRA_PYTHONPATH} BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" \
       TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=2 A13_OUT="${A13_OUT:-${V%/code}/out}" A13_TRAIN_CKPT="${V%/code}/trained/links"
cd "$V/scripts/v3" || exit 1
echo "$(hostname) $(date '+%F %T') commit=$(git -C $V rev-parse --short HEAD) root=$ROOT $*"
"${BRACE_PYTHON:-/wd/users/s24124/BRACE/.venv/bin/python}" -u "$@"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
