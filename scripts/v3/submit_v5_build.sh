#!/bin/bash
# v5 (PLAN_V5_nasdaq.md) build chain after the 16 data jobs: tables, registered windows, deep books (G1), deep windows
# (G2), buy mirrors (G-mirror, descriptive setting). Large-memory nodes only (n174, n178).
#   bash submit_v5_build.sh "TICKER:JOBID ..."   (the data jobs)
cd /wd/users/s24124/brace_v3 || exit 1
S=code/scripts/v3/v3.sbatch; L=logs/v5
NQ=/wd/users/s24124/brace_v3/roots/nq_v5; MR=$NQ/markets/nqv5
declare -A D; ALL=""
for p in $1; do D[${p%%:*}]=${p##*:}; ALL="$ALL:${p##*:}"; done
sb() { sbatch --parsable -p lowpr -c 2 -t 12:00:00 "$@"; }
tab=$(sb -w n178 -J v5tab -d afterok$ALL -o $L/tables_%j.out $S $MR v5_build.py tables)
echo "tables $tab" >> $L/jobs.txt
DEEP=""
for tk in NVDA AAPL GOOG TSLA INTC AMD AMZN MSFT; do j=$(sb -w n174 -J v5deep_$tk -d afterok:${D[$tk]} -o $L/deep_${tk}_%j.out $S $MR v5_build.py deep $tk); DEEP="$DEEP:$j"; done
for tk in AVGO CSCO NFLX FB CMCSA PEP PYPL QCOM; do j=$(sb -w n178 -J v5deep_$tk -d afterok:${D[$tk]} -o $L/deep_${tk}_%j.out $S $MR v5_build.py deep $tk); DEEP="$DEEP:$j"; done
echo "deep ${DEEP//:/ }" >> $L/jobs.txt
for dr in rp_nq rp_nqb rp_nqc; do
  w=$(sb -w n174 -J v5win_$dr -d afterok$ALL -o $L/win_${dr}_%j.out $S $NQ build_win.py /wd/users/s24124/brace_v3/tasks/v5_${dr}_spec.json 4096)
  dw=$(sb -w n174 -J v5dw_$dr -d afterok:$w$DEEP -o $L/deepwin_${dr}_%j.out $S $NQ v5_build.py win $dr)
  mb=$(sb -w n174 -J v5mb_$dr -d afterok:$dw -o $L/mirror_${dr}_%j.out $S $NQ v4d_build.py $dr)
  echo "$dr win $w deepwin $dw mirror $mb" >> $L/jobs.txt
done
tail -5 $L/jobs.txt
