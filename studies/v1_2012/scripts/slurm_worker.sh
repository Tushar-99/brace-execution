#!/bin/bash
#SBATCH -J brace_worker
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH -c 12
#SBATCH -t 1-12:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_worker_%j.out
# Extra worker for the shared job queue (claims and run registry live on the shared /wd/users volume).
# It helps with training, then with each later phase as the main driver on n65 (scripts/resume_all.sh)
# writes that phase's job list, and exits when the main driver has finished or nothing is left.
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
SLOTS=""
# use the GPU ids SLURM gives us (ConstrainDevices=no: they are the node's physical ids, e.g. "1")
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
T0=$(date +%s)
echo "worker $(hostname) start $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader

$PY -u scripts/run_jobs.py logs/jobs_resume.jsonl --gpus "$SLOTS" --per-gpu 1
echo "TRAIN_DONE $(date +%T)"

for name in eval eval_e8k special; do
  f=logs/jobs_$name.jsonl
  # wait until the main driver writes this phase's list (fresh file, finished writing)
  until [ -f "$f" ] && [ "$(stat -c %Y "$f")" -ge "$T0" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 20 ]; do
    grep -qE 'SPECIAL_DONE|ALL_DONE' logs/resume_all.out 2>/dev/null && { echo "main driver finished; exiting"; exit 0; }
    sleep 60
  done
  echo "PHASE $name $(date +%T)"
  $PY -u scripts/run_jobs.py "$f" --gpus "$SLOTS" --per-gpu 1
done
echo "WORKER_DONE $(date +%T)"
