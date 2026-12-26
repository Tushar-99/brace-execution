#!/bin/bash
#SBATCH -N 1
#SBATCH -c 12
#SBATCH -t 2-00:00:00
# A13 pool job: run_pool.sbatch TASKFILE [PAR]. Each line: ROOT EXP SET POLICIES [run_eval flags]; PAR tasks at a time
# (2 CPU threads each). run_eval.py skips finished outputs, so a task list can be re-run safely.
F=/wd/users/s24124/BRACE_v2/full_implementation; A=/wd/users/s24124/BRACE_v2/review_A13
export F A POOL_LOGS A13_OUT EVAL_SCRIPT X2_CKPT
TASKS=$(readlink -f "$1"); PAR=${2:-6}
cd $A/scripts || exit 1
echo "$(hostname) $(date '+%F %T') pool $TASKS par=$PAR"
run_task() {
  local ROOT=$1; shift
  local tag; tag=$(echo "$*" | md5sum | cut -c1-8)
  BRACE_ROOT=$ROOT PYTHONPATH=$F/src:$A/scripts BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /wd/users/s24124/BRACE/.venv/bin/python -u ${EVAL_SCRIPT:-run_eval.py} "$@" \
    > ${POOL_LOGS:-$A/logs/pool}/${1}_${2}_${tag}.log 2>&1; local rc=$?
  echo "$(date "+%F %T") task exit $rc : $1 $2 $tag"
}
export -f run_task
grep -v "^#" "$TASKS" | grep -v '^\s*$' | xargs -P $PAR -L 1 bash -c 'run_task "$@"' _
echo "$(date '+%F %T') pool done"
