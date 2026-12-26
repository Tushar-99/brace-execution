#!/bin/bash
#SBATCH -J brace_es
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_es_%j.out
# Development tuning of the ES trainer (training simulator only). ES_GPU picks the GPU (n72 GPU 0 has a dead fan).
#   sbatch -w n72 --gres=gpu:2 -c 4 --export=ALL,ES_GPU=1 scripts/slurm_es_dev.sh qr 200000 [configs]
cd /wd/users/s24124/BRACE || exit 1
[ -n "$ES_GPU" ] && export CUDA_VISIBLE_DEVICES=$ES_GPU     # otherwise keep the GPU SLURM allocated
echo "es dev $(hostname) $(date '+%F %T') gpu=$CUDA_VISIBLE_DEVICES args=$*"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
.venv/bin/python -u scripts/es_dev_tune.py "$@" 2>&1 | grep --line-buffered -v Warning
