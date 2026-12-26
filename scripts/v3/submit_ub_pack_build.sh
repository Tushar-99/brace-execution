#!/bin/bash
# UrgencyBench (PLAN_V6_benchmark.md): packed build chain of one equity venue (5 jobs):
#   data (all assets) -> deep (all assets) + tables -> registered windows (3 draws) -> deep windows -> buy mirrors
#   NODEOPT="-w n174" C=16 P=8 bash submit_ub_pack_build.sh VENUE
cd /wd/users/s24124/brace_v3 || exit 1
V=$1; L=logs/v6; PK=code/scripts/v3/ub_pack.sbatch; C=${C:-8}; P=${P:-8}
R=/wd/users/s24124/brace_v3/roots/${V}_v6; MR=$R/markets/${V}v6; Q=$L/packs; mkdir -p $Q
PY=/wd/users/s24124/BRACE/.venv/bin/python
read -r -a ASSETS <<< "$(cd code/scripts/v3 && $PY -c "from ub_registry import VENUES; print(' '.join(VENUES['$V']['assets']))")"
read -r -a DRAWS <<< "$(cd code/scripts/v3 && $PY -c "from ub_registry import TASKS; print(' '.join(next(t for t in TASKS.values() if t.get('key')=='$V')['draws']))")"
: > $Q/${V}_data.txt; : > $Q/${V}_deep.txt; : > $Q/${V}_win.txt; : > $Q/${V}_dw.txt; : > $Q/${V}_mb.txt
for tk in "${ASSETS[@]}"; do echo "$MR ub_build.py data $V $tk" >> $Q/${V}_data.txt; echo "$MR ub_build.py deep $V $tk" >> $Q/${V}_deep.txt; done
echo "$MR ub_build.py tables $V" >> $Q/${V}_deep.txt
for dr in "${DRAWS[@]}"; do
  echo "$R build_win.py /wd/users/s24124/brace_v3/tasks/v6_${dr}_spec.json 4096" >> $Q/${V}_win.txt
  echo "$R ub_build.py win $V $dr" >> $Q/${V}_dw.txt; echo "$R ub_build.py mirror $V $dr" >> $Q/${V}_mb.txt
done
sb() { sbatch --parsable -p lowpr $NODEOPT -t 1-00:00:00 "$@"; }
d=$(sb -c $C -J ubP_${V}_data -o $L/${V}_pack_data_%j.out $PK $Q/${V}_data.txt $P)
e=$(sb -c $C -J ubP_${V}_deep -d afterok:$d -o $L/${V}_pack_deep_%j.out $PK $Q/${V}_deep.txt $P)
w=$(sb -c 6 -J ubP_${V}_win -d afterok:$d -o $L/${V}_pack_win_%j.out $PK $Q/${V}_win.txt 3)
dw=$(sb -c 6 -J ubP_${V}_dw -d afterok:$w:$e -o $L/${V}_pack_dw_%j.out $PK $Q/${V}_dw.txt 3)
mb=$(sb -c 6 -J ubP_${V}_mb -d afterok:$dw -o $L/${V}_pack_mb_%j.out $PK $Q/${V}_mb.txt 3)
echo "$V packed build: data $d deep+tables $e win $w deepwin $dw mirror $mb (${#ASSETS[@]} assets, ${DRAWS[*]})" | tee -a $L/jobs.txt
