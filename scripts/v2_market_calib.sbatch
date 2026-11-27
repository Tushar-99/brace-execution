#!/bin/bash
#SBATCH -p gpuq
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/market_calib_%j.out
# v2 extra markets, calibration (GPU): untouched stocks, IEX, CHI-X evaluation simulators
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F
[ -n "$V2_GPU" ] && export CUDA_VISIBLE_DEVICES=$V2_GPU     # n69: GPU 0 has a dead fan
PY=/wd/users/s24124/BRACE/.venv/bin/python
for m in ${MARKETS:-untouched iex chix}; do $PY -I -u scripts/v2_market.py calib $m 2>&1 | grep --line-buffered -v Warning; done
echo "V2_MARKETS_CALIB_DONE $(date '+%F %T')"
