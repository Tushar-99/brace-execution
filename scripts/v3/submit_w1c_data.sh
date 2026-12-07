#!/bin/bash
# v3 W1c data (PLAN_V3_W1c.md + amend1): events (bounded memory) -> deep tables -> constants tables -> windows.
# Slurm here does not track memory, so the CPU requests bound how many jobs share a node:
#   data -c 4 (~5-10 GB), deep -c 6 (<= 20 GB), windows -c 8 (~25 GB), val tables -c 8 (~40 GB);
#   train-half tables (~110 GB each) pinned to the 250 GB node n178, one after the other.
set -euo pipefail
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
W=$V/roots/w1c
S=$V/code/scripts/v3/v3.sbatch
X='n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]'
L=$V/logs/w1c_jobs.txt
TK="AAPL AMD AMZN AVGO CMCSA CSCO GOOG INTC META MSFT NFLX NVDA PEP PYPL QCOM TSLA"
cd "$V"
echo "# $(date '+%F %T') submit_w1c_data.sh" >> $L
sub() { sbatch --parsable "$@"; }
declare -A DATA DEEP
for m in iexw1ca iexw1cb iexw1cv; do
  ids=""; dids=""
  for t in $TK; do
    j=$(sub -p lowpr -x "$X" -c 4 -t 1-00:00:00 -J w1d_${m: -1}$t -o logs/w1c_data_${m}_${t}_%j.out $S $W/markets/$m w1c_build.py data $m $t)
    d=$(sub -p lowpr -x "$X" -c 6 -t 2-00:00:00 -d afterok:$j -J w1p_${m: -1}$t -o logs/w1c_deep_${m}_${t}_%j.out $S $W/markets/$m w1c_build.py deep $m $t)
    echo "data $m $t $j deep $d" >> $L
    ids="$ids:$j"; dids="$dids:$d"
  done
  DATA[$m]=$ids; DEEP[$m]=$dids
done
ta=$(sub -p lowpr -w n178 -c 2 -t 12:00:00 -d afterok${DATA[iexw1ca]} -J w1t_a -o logs/w1c_tables_iexw1ca_%j.out $S $W/markets/iexw1ca w1c_build.py tables iexw1ca)
tb=$(sub -p lowpr -w n178 -c 2 -t 12:00:00 -d afterok${DATA[iexw1cb]}:$ta -J w1t_b -o logs/w1c_tables_iexw1cb_%j.out $S $W/markets/iexw1cb w1c_build.py tables iexw1cb)
tv=$(sub -p lowpr -x "$X" -c 8 -t 12:00:00 -d afterok${DATA[iexw1cv]} -J w1t_v -o logs/w1c_tables_iexw1cv_%j.out $S $W/markets/iexw1cv w1c_build.py tables iexw1cv)
echo "tables iexw1ca $ta iexw1cb $tb iexw1cv $tv" >> $L
for n in 0 1 2 3; do
  m=iexw1ca; [ $n -ge 2 ] && m=iexw1cb
  w=$(sub -p lowpr -x "$X" -c 8 -t 1-00:00:00 -d afterok${DEEP[$m]} -J w1w_tr$n -o logs/w1c_win_dv_tr${n}_%j.out $S $W w1c_build.py win dv_tr$n)
  echo "win dv_tr$n $w" >> $L
done
w=$(sub -p lowpr -x "$X" -c 8 -t 1-00:00:00 -d afterok${DEEP[iexw1cv]} -J w1w_val -o logs/w1c_win_dv_val_%j.out $S $W w1c_build.py win dv_val)
echo "win dv_val $w" >> $L
tail -n 60 $L
