#!/bin/bash
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/market_data_%x_%A_%a.out
# v2 extra market, data step: one ticker per array task.  sbatch -J v2-mkt-iex --array=0-15%6 --export=ALL,MARKET=iex ...
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
PY=/wd/users/s24124/BRACE/.venv/bin/python
tk=$($PY -I -c "import sys; sys.path.insert(0,'scripts'); from v2_market import MARKETS; print(MARKETS['$MARKET']['assets'][$SLURM_ARRAY_TASK_ID])")
echo "$(date '+%F %T') $MARKET $tk on $(hostname)"
$PY -I -u scripts/v2_market.py data $MARKET $tk 2>&1 | grep --line-buffered -v Warning || exit 1
