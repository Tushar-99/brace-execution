#!/bin/bash
#SBATCH -J n25_srch
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_srch_%j.out
# Nasdaq 2025 study, part 2 (method search, configs/n25_search.yaml): training lists t3, t4, evaluation list ev2.
# N25_ROLE=train: training only (any GPU model); default: training then evaluation (GTX 1080 Ti only).
#   sbatch -w n76 --gres=gpu:1 -c 6 --export=ALL,N25_ROLE=train,SLOTS_PER_GPU=3 scripts/n25_worker2.sh
cd /wd/users/s24124/BRACE || exit 1
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src BRACE_HEAVY_REGEX=""
PY=.venv/bin/python
R=$BRACE_ROOT/logs
IFS=: read -ra G <<< "${N25_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""; for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "n25 search worker role=${N25_ROLE:-all} $(hostname) $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
if [ "$N25_ROLE" = train ]; then LISTS="t3 t4"; else LISTS="t3 t4 ev2"
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "1080 Ti" || { echo "evaluations need a GTX 1080 Ti node"; exit 1; }; fi
for L in $LISTS; do
  $PY -u scripts/run_jobs.py $R/jobs_n25_$L.jsonl --gpus "$SLOTS" --per-gpu 1
  echo "N25_${L}_DONE $(date '+%F %T')"
done
