#!/bin/bash
#SBATCH -N 1
#SBATCH -c 2
#SBATCH -t 1-00:00:00
# A13 CPU evaluation job.  sbatch -p lowpr,week -x "n[36,66,74-79,84]" -J a13x -o <log> run_eval.sbatch ROOT ARGS...
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_v2/review_A13
ROOT=$1; shift
export BRACE_ROOT=$ROOT PYTHONPATH=$F/src:$A/scripts BRACE_DEVICE=${BRACE_DEVICE:-cpu} TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
[ "$BRACE_DEVICE" = cpu ] && export CUDA_VISIBLE_DEVICES=""
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') root=$ROOT $*"
/wd/users/s24124/BRACE/.venv/bin/python -u run_eval.py "$@"
rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc
