#!/bin/bash
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a10_cpu_%j.out
# Amendment A10 replay lists on cluster CPU nodes (same rule as A9: every replay result from CPU, BRACE_DEVICE=cpu):
# fr10 (fill diagnostics of the fixed policies on rp_test, rp_iex_test, rp_chix_test), then ev10r (stack@qrr on the
# twelve replay sets) and fr10q (its fill diagnostics); ev10r and fr10q wait for logs/A10_T10_DONE (the five
# stack@qrr policies synced from the DGX). Claims in logs/claims let any number of workers share the lists.
#   sbatch -J a10-cpu -p lowpr,week -x "n[36,66,74-79,84,91,105]" -c 8 --export=ALL,SLOTS=3 scripts/a10_cpu_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
PY=$BRACE_PY
SL=""; for ((k = 0; k < ${SLOTS:-3}; k++)); do SL+="${SL:+,}cpu$k"; done
echo "a10 cpu worker $(hostname) $(date '+%F %T') slots=$SL $(free -g | awk '/Mem/{print $2" GB, "$7" GB available"}') $(lscpu | grep -m1 'Model name')"
for l in ${LISTS:-fr10 ev10r fr10q}; do
  for try in 1 2 3; do
    echo "$(date '+%F %T') list $l start (try $try)"
    $PY -u scripts/run_jobs.py logs/jobs_v2_$l.jsonl --gpus "$SL" --per-gpu 1 --no-barrier >> logs/a10_cpu_${SLURM_JOB_ID}_$l.out 2>&1
    rc=$?; echo "$(date '+%F %T') list $l done (exit $rc)"
    [ $rc = 0 ] && break; sleep 120
  done
done
echo "a10 cpu worker finished $(date '+%F %T')"
