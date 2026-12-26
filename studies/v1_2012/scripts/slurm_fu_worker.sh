#!/bin/bash
#SBATCH -J brace_fu
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_fu_%j.out
# Follow-up study worker (configs/followup_prereg.yaml; job lists from python -m brace.exp.followup lists).
#   sbatch -w n76 --gres=gpu:1 -c 8 scripts/slurm_fu_worker.sh gp100   list A -> training -> barrier -> list B
#   sbatch -w n72 --gres=gpu:2 -c 12 --export=ALL,FU_GPUS=1 scripts/slurm_fu_worker.sh train   (n72 GPU 0 has a dead fan)
# Evaluations (lists A and B) run only on Quadro GP100 nodes, so common random numbers hold exactly.
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
ROLE=${1:-gp100}
IFS=: read -ra G <<< "${FU_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"     # FU_GPUS=1 or 0:1 (":" survives sbatch --export)
SLOTS=""
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "fu worker role=$ROLE $(hostname) start $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
if [ "$ROLE" = gp100 ]; then
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q GP100 || { echo "not a GP100 node; exiting"; exit 1; }
  $PY -u scripts/run_jobs.py logs/jobs_fu_a.jsonl --gpus "$SLOTS" --per-gpu 1 --no-barrier
  echo "FU_A_DONE $(date +%T)"
  $PY -u scripts/run_jobs.py logs/jobs_fu_train.jsonl --gpus "$SLOTS" --per-gpu 1      # ends with the training barrier
  echo "FU_TRAIN_DONE $(date +%T)"
  $PY -u scripts/run_jobs.py logs/jobs_fu_b.jsonl --gpus "$SLOTS" --per-gpu 1
  echo "FU_B_DONE $(date +%T)"
else
  $PY -u scripts/run_jobs.py logs/jobs_fu_train.jsonl --gpus "$SLOTS" --per-gpu 1 --no-barrier
  echo "FU_TRAIN_DONE $(date +%T)"
fi
