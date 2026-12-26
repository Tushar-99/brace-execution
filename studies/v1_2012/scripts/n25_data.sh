#!/bin/bash
#SBATCH -J n25_data
#SBATCH -p day
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 06:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_data_%j.out
# Nasdaq 2025 study, step 1: events of every asset from the rebuilt books (brace/data/itch.py).
cd /wd/users/s24124/BRACE || exit 1
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src
.venv/bin/python -u -c "
from brace.utils.common import load_config
from brace.data.itch import build_all
build_all(load_config())
print('N25_DATA_DONE')" 2>&1 | grep --line-buffered -v Warning
