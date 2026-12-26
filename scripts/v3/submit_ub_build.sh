#!/bin/bash
# UrgencyBench (PLAN_V6_benchmark.md): build chain of one equity venue: data -> tables, deep (G1) -> registered windows ->
# deep windows (G2) -> buy mirrors.   NODEOPT="-w n174" CPU=2 bash submit_ub_build.sh VENUE
cd /wd/users/s24124/brace_v3 || exit 1
V=$1; S=code/scripts/v3/v3.sbatch; L=logs/v6; CPU=${CPU:-2}
R=/wd/users/s24124/brace_v3/roots/${V}_v6; MR=$R/markets/${V}v6
PY=/wd/users/s24124/BRACE/.venv/bin/python
read -r -a ASSETS <<< "$(cd code/scripts/v3 && $PY -c "from ub_registry import VENUES; print(' '.join(VENUES['$V']['assets']))")"
read -r -a DRAWS <<< "$(cd code/scripts/v3 && $PY -c "from ub_registry import TASKS; print(' '.join(next(t for t in TASKS.values() if t.get('key')=='$V')['draws']))")"
sb() { sbatch --parsable -p lowpr $NODEOPT -c $CPU -t 12:00:00 "$@"; }
ALL=""; DEEP=""
for tk in "${ASSETS[@]}"; do
  d=$(sb -J ub${V}_d_$tk -o $L/${V}_data_${tk}_%j.out $S $MR ub_build.py data $V $tk); ALL="$ALL:$d"
  e=$(sb -J ub${V}_e_$tk -d afterok:$d -o $L/${V}_deep_${tk}_%j.out $S $MR ub_build.py deep $V $tk); DEEP="$DEEP:$e"
done
tab=$(sb -J ub${V}_tab -d afterok$ALL -o $L/${V}_tables_%j.out $S $MR ub_build.py tables $V)
echo "$V data+deep ${#ASSETS[@]} assets: data${ALL//:/ } | deep${DEEP//:/ } | tables $tab" >> $L/jobs.txt
for dr in "${DRAWS[@]}"; do
  w=$(sb -J ub${V}_w_$dr -d afterok$ALL -o $L/${V}_win_${dr}_%j.out $S $R build_win.py /wd/users/s24124/brace_v3/tasks/v6_${dr}_spec.json 4096)
  dw=$(sb -J ub${V}_dw_$dr -d afterok:$w$DEEP -o $L/${V}_deepwin_${dr}_%j.out $S $R ub_build.py win $V $dr)
  mb=$(sb -J ub${V}_mb_$dr -d afterok:$dw -o $L/${V}_mirror_${dr}_%j.out $S $R ub_build.py mirror $V $dr)
  echo "$V $dr win $w deepwin $dw mirror $mb" >> $L/jobs.txt
done
echo "$V submitted: ${#ASSETS[@]} assets, draws ${DRAWS[*]}"
