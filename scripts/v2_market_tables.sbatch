#!/bin/bash
#SBATCH -p lowpr
#SBATCH -w n141
#SBATCH -c 4
#SBATCH -t 8:00:00
#SBATCH -J v2-mkt-tab
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/market_tables_%j.out
# v2 extra markets, stage 1 of the two-stage calibration (CPU, large memory): QR tables of each evaluation split.
# Stage 2 (price-move fit, GPU) runs on the DGX: scripts/v2_market.py fit <m>.
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F OMP_NUM_THREADS=4
PY=/wd/users/s24124/BRACE/.venv/bin/python
echo "market tables on $(hostname) $(date '+%F %T')"
for m in ${MARKETS:-crypto}; do
  /usr/bin/time -v $PY -I -u scripts/v2_market.py tables $m 2>&1 | grep --line-buffered -vE "Warning" | grep --line-buffered -vE "^\s+(Page|Volunt|Invol|Swaps|File sys|Socket|Signals|Exit status|Average|Minor|Major|Percent|System time|User time|Command)" || exit 1
done
echo "V2_MARKET_TABLES_DONE $(date '+%F %T')"
