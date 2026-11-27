#!/bin/bash
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a11_cpu_%j.out
# Amendment A11: replay lists of one dataset on a cluster CPU node (every replay result from CPU, BRACE_DEVICE=cpu, as
# in A9 / A10): evxr (the Nasdaq-trained policies), evr (the policies trained on the dataset; gated on A11_TRAIN_DONE),
# fr (fill diagnostics on rp_test; gated on A11_TRAIN_DONE). Claims in the root's logs/claims share the jobs.
#   sbatch -J a11-cpu-iex -p lowpr,week -x "n[36,66,74-79,84,91,105]" -c 8 --export=ALL,DS=iex,SLOTS=3 scripts/a11_cpu_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
R=/wd/users/s24124/BRACE_A11/$DS
cd $F || exit 1
export BRACE_ROOT=$R PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
PY=$BRACE_PY
SL=""; for ((k = 0; k < ${SLOTS:-3}; k++)); do SL+="${SL:+,}cpu$k"; done
echo "a11 cpu worker $DS $(hostname) $(date '+%F %T') slots=$SL $(free -g | awk '/Mem/{print $2" GB, "$7" GB available"}') $(lscpu | grep -m1 'Model name')"
for l in ${LISTS:-evxr evr fr}; do
  for try in 1 2 3; do
    echo "$(date '+%F %T') list $l start (try $try)"
    $PY -u scripts/run_jobs.py $R/logs/jobs_a11_$l.jsonl --gpus "$SL" --per-gpu 1 --no-barrier >> $R/logs/a11_cpu_${SLURM_JOB_ID}_$l.out 2>&1
    rc=$?; echo "$(date '+%F %T') list $l done (exit $rc)"
    [ $rc = 0 ] && break; sleep 120
  done
done
echo "a11 cpu worker finished $(date '+%F %T')"
