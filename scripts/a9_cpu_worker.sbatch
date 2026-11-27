#!/bin/bash
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a9_cpu_%j.out
# Amendment A9b replay evaluations on cluster CPU nodes (configs/v2_prereg.yaml): the same replay code as on the GPU
# (brace.replay, BRACE_DEVICE=cpu; every replay result comes from CPU, results/v2/a9/cpu_vs_gpu.json), any number of
# workers at once (claims in logs/claims). Lists: ev5 (replay sets) -> ev5hc / ev5hg (checks and gate of the forty
# stocks' replay, gated on logs/A9_HO40_SIM) -> ev5h (their replay, gated on logs/A9_REPLAY_CHECKED_HO40).
#   sbatch -p lowpr,week -x "n[36,66,74-79,84]" -c 8 --export=ALL,SLOTS=4 scripts/a9_cpu_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
PY=$BRACE_PY
SL=""; for ((k = 0; k < ${SLOTS:-4}; k++)); do SL+="${SL:+,}cpu$k"; done
echo "a9 cpu worker $(hostname) $(date '+%F %T') slots=$SL $(free -g | awk '/Mem/{print $2" GB, "$7" GB available"}')"
# 2026-11-19 11:40: ev5 runs without the end barrier (ev5h does not depend on it), and a runner that dies on a
# file-system error (the /wd outage of 10:14) is restarted up to three times instead of the worker moving on.
for l in ${LISTS:-ev5 ev5hc ev5hg ev5h}; do
  NB=""; [ "$l" = ev5 ] && NB="--no-barrier"
  for try in 1 2 3; do
    echo "$(date '+%F %T') list $l start (try $try)"
    $PY -u scripts/run_jobs.py logs/jobs_v2_$l.jsonl --gpus "$SL" --per-gpu 1 $NB >> logs/a9_cpu_${SLURM_JOB_ID}_$l.out 2>&1
    rc=$?; echo "$(date '+%F %T') list $l done (exit $rc)"
    [ $rc = 0 ] && break; sleep 120
  done
done
echo "a9 cpu worker finished $(date '+%F %T')"
