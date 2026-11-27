#!/bin/bash
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_A12/logs/a12_cpu_%j.out
# Amendment A12: cluster CPU lists of one A12 root (ROOT = folder name under /wd/users/s24124/BRACE_A12), every replay
# result from CPU (BRACE_DEVICE=cpu, as A9-A11). LISTS in order; a list waits until its file exists (the evaluation lists
# of a fill-calibrated root are written by its DGX calibration and arrive with the pull) and run_jobs honours its .wait.
#   sbatch -J a12-cpu-main -p lowpr,week -x "n[36,66,74-79,84,91,105]" -c 12 --export=ALL,ROOT=main,LISTS=pr,SLOTS=4 scripts/a12_cpu_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
R=/wd/users/s24124/BRACE_A12/$ROOT
cd $F || exit 1
export BRACE_ROOT=$R PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
PY=$BRACE_PY
SL=""; for ((k = 0; k < ${SLOTS:-4}; k++)); do SL+="${SL:+,}cpu$k"; done
echo "a12 cpu worker $ROOT $(hostname) $(date '+%F %T') lists=$LISTS slots=$SL $(lscpu | grep -m1 'Model name')"
for l in $LISTS; do
  until [ -f $R/logs/jobs_a12_$l.jsonl ]; do sleep 300; done
  for try in 1 2 3; do
    echo "$(date '+%F %T') list $l start (try $try)"
    $PY -u scripts/run_jobs.py $R/logs/jobs_a12_$l.jsonl --gpus "$SL" --per-gpu 1 --no-barrier >> $R/logs/a12_cpu_${SLURM_JOB_ID}_$l.out 2>&1
    rc=$?; echo "$(date '+%F %T') list $l done (exit $rc)"
    [ $rc = 0 ] && break; sleep 120
  done
done
echo "a12 cpu worker finished $(date '+%F %T')"
