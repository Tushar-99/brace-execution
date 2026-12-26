#!/bin/bash
#SBATCH -J brace_eval
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_eval_worker_%j.out
# Evaluation helper: evaluates already-trained policies immediately (no training barrier; slowest chunks
# first), then follows the regular eval / e8k / special phases of the main driver like slurm_worker.sh.
# Shares the queue through logs/claims and the run registry, so nothing is evaluated twice.
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0}"
SLOTS=""
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
T0=$(date +%s)
H=$(hostname -s)
echo "eval worker $H start $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader

$PY -u scripts/run_all.py eval --no-barrier --tag "_early_$H" --gpus "$SLOTS" --per-gpu 1 > "logs/phase_eval_early_$H.out" 2>&1
echo "EARLY_EVAL_DONE $(date +%T)"

for name in eval eval_e8k special; do
  f=logs/jobs_$name.jsonl
  until [ -f "$f" ] && [ "$(stat -c %Y "$f")" -ge "$T0" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 20 ]; do
    grep -qE 'SPECIAL_DONE|ALL_DONE' logs/resume_all.out 2>/dev/null && { echo "main driver finished; exiting"; exit 0; }
    sleep 60
  done
  echo "PHASE $name $(date +%T)"
  $PY -u scripts/run_jobs.py "$f" --gpus "$SLOTS" --per-gpu 1
done
echo "WORKER_DONE $(date +%T)"
