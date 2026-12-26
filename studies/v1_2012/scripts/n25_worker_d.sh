#!/bin/bash
#SBATCH -J n25_d
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 20:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_d_%j.out
# Nasdaq 2025 study, stage D (configs/n25_search.yaml, stage_d): training list t7c (stage-D runs except the seed
# ensembles) on any GPU model; evaluation runs on the DGX B200. Optional: FRESH_TICKERS="A B" runs the fresh-stock data
# step for these stocks (BRACE_N25F) on this node's CPUs before/alongside training.
#   sbatch -w n76 --gres=gpu:1 -c 8 --export=ALL,SLOTS_PER_GPU=3,FRESH_TICKERS="TSLA AVGO" scripts/n25_worker_d.sh
cd /wd/users/s24124/BRACE || exit 1
export PYTHONPATH=src BRACE_HEAVY_REGEX="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python
R=/wd/users/s24124/BRACE_N25/logs
IFS=: read -ra G <<< "${N25_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""; for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "n25 stage-D worker $(hostname) $(date '+%F %T') slots=$SLOTS fresh=${FRESH_TICKERS:-none}"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
if [ -n "${FRESH_TICKERS:-}" ]; then
  ( for tk in $FRESH_TICKERS; do
      BRACE_ROOT=/wd/users/s24124/BRACE_N25F $PY -u scripts/n25_fresh_calib.py data $tk 2>&1 | grep --line-buffered -v Warning
    done ) >> /wd/users/s24124/BRACE_N25F/logs/fresh_data_$(hostname).out 2>&1 &
fi
if [ "${SLOTS_PER_GPU:-3}" -gt 0 ]; then
  BRACE_ROOT=/wd/users/s24124/BRACE_N25 $PY -u scripts/run_jobs.py $R/jobs_n25_t7c.jsonl --gpus "$SLOTS" --per-gpu 1
  echo "N25_t7c_DONE $(date '+%F %T')"
fi
wait
echo "worker finished $(date '+%F %T')"
