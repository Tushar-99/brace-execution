#!/bin/bash
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a9_worker_%j.out
# Amendment A9 worker (configs/v2_prereg.yaml): replay checks (ev5c) -> gate (ev5g, writes logs/A9_REPLAY_CHECKED only if
# every check passed) -> replay evaluations (ev5) -> forty more stocks, simulators and replay (ev4, gated on
# logs/A9_HO40_READY). Any number of workers at once (claims in logs/claims); resumable.
#   sbatch -J a9-work -w n72 --gres=gpu:1 -c 6 --export=ALL,V2_GPUS=0 scripts/a9_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
PY=$BRACE_PY
IFS=: read -ra G <<< "${V2_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""; for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-2}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "a9 worker $(hostname) $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,memory.total --format=csv,noheader
for l in ev5c ev5g ev5 ev4; do
  echo "$(date '+%F %T') list $l start"
  $PY -u scripts/run_jobs.py logs/jobs_v2_$l.jsonl --gpus "$SLOTS" --per-gpu 1 >> logs/a9_worker_${SLURM_JOB_ID}_$l.out 2>&1
  echo "$(date '+%F %T') list $l done (exit $?)"
done
echo "a9 worker finished $(date '+%F %T')"
