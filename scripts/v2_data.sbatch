#!/bin/bash
#SBATCH -J v2-data
#SBATCH -c 2
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/data_%A_%a.out
# v2 data step, one ticker per array task (20 tickers: 16 universe + 4 untouched)
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
TICKERS=(AAPL AMZN AVGO CMCSA CSCO GOOG MSFT NFLX PEP PYPL QCOM TSLA AMD FB INTC NVDA ADBE COST MU SBUX)
tk=${TICKERS[$SLURM_ARRAY_TASK_ID]}
cd $F || exit 1
echo "$(date '+%F %T') $tk on $(hostname)"
BRACE_ROOT=$F /wd/users/s24124/BRACE/.venv/bin/python -I -u scripts/v2_data_one.py $tk 2>&1 | grep --line-buffered -v Warning || exit 1
