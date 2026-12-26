#!/bin/bash
#SBATCH -J brace_fu
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_fu_%j.out
# Follow-up worker, GTX 1080 Ti nodes (configs/followup_prereg.yaml):
#   logs/jobs_fu_ta.jsonl (training + runs needing no new policy) -> barrier -> logs/jobs_fu_b.jsonl
#   sbatch -w n72 --gres=gpu:2 -c 12 --export=ALL,FU_GPUS=1 scripts/slurm_fu_worker2.sh   (n72 GPU 0: dead fan)
#   sbatch -w n69 --gres=gpu:1 -c 4 --export=ALL,SLOTS_PER_GPU=2 scripts/slurm_fu_worker2.sh
# Role "train" (any GPU model): training jobs only, no evaluations.
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
ROLE=${1:-all}
IFS=: read -ra G <<< "${FU_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "fu worker role=$ROLE $(hostname) start $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
if [ "$ROLE" = train ]; then
  $PY -u scripts/run_jobs.py logs/jobs_fu_train.jsonl --gpus "$SLOTS" --per-gpu 1 --no-barrier
  echo "FU_TRAIN_DONE $(date +%T)"; exit 0
fi
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "1080 Ti" || { echo "evaluations need a GTX 1080 Ti node"; exit 1; }
$PY -u scripts/run_jobs.py logs/jobs_fu_ta.jsonl --gpus "$SLOTS" --per-gpu 1        # ends with the cross-host barrier
echo "FU_TA_DONE $(date +%T)"
$PY -u scripts/run_jobs.py logs/jobs_fu_b.jsonl --gpus "$SLOTS" --per-gpu 1
echo "FU_B_DONE $(date +%T)"
