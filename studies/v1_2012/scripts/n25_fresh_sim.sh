#!/bin/bash
#SBATCH -J n25_fresh
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25F/logs/slurm_fresh_%j.out
# Stage D fresh confirmation stocks (BRACE_N25F): data step for FRESH_TICKERS here, wait until all five stocks' events
# exist (others run on other nodes), then the simulator (scripts/n25_fresh_calib.py sim) on this node's GPU.
#   sbatch -w n72 --gres=gpu:1 -c 8 --mem=56G --export=ALL,FRESH_TICKERS=NVDA scripts/n25_fresh_sim.sh
cd /wd/users/s24124/BRACE || exit 1
export PYTHONPATH=src BRACE_ROOT=/wd/users/s24124/BRACE_N25F OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
[ -n "${FRESH_GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$FRESH_GPU      # n72: GPU 0 has a dead fan, use GPU 1
PY=.venv/bin/python
F=/wd/users/s24124/BRACE_N25F
echo "fresh $(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
for tk in ${FRESH_TICKERS:-}; do $PY -u scripts/n25_fresh_calib.py data $tk 2>&1 | grep --line-buffered -v Warning; done
until [ "$(ls $F/data/processed/events_*.parquet 2>/dev/null | wc -l)" -ge 5 ] && [ "$(ls $F/data/processed/meta_*.json 2>/dev/null | wc -l)" -ge 5 ]; do sleep 60; done
echo "all events present $(date '+%F %T')"
$PY -u scripts/n25_fresh_calib.py sim 2>&1 | grep --line-buffered -v Warning
echo "fresh job finished $(date '+%F %T')"
