#!/bin/bash
# v5 (PLAN_V5_nasdaq.md) evaluation shards and report, after the build chain (submit_v5_build.sh) and gate G3.
#   NODEOPT="-w n174" or NODEOPT="-x <list>" bash submit_v5_eval.sh SHARDS [DEP_IDS(colon list)] [REPORT_EXTRA_DEP]
# a14 (tested, h = 0) at normal priority; flat, h60, buy (descriptive) at nice 100. Units as v4b/v4d (25 per draw).
cd /wd/users/s24124/brace_v3 || exit 1
S=code/scripts/v3/v3.sbatch; L=logs/v5; NQ=/wd/users/s24124/brace_v3/roots/nq_v5
N=${1:-5}; DEP=${2:+-d afterok:$2}
ALL=""
for st in a14 flat h60 buy; do
  nice=""; [ $st != a14 ] && nice="--nice=100"
  for dr in rp_nq rp_nqb rp_nqc; do
    ids=""
    for k in $(seq 0 $((N-1))); do
      j=$(sbatch --parsable -p lowpr $NODEOPT -c 2 -t 12:00:00 $nice $DEP -J v5e_${st}_${dr#rp_}_$k -o $L/eval_${st}_${dr}_k${k}_%j.out $S $NQ v4d_eval.py $st $dr $k $N)
      ids="$ids $j"; ALL="$ALL:$j"
    done
    echo "eval $st $dr$ids" >> $L/jobs.txt
  done
done
rep=$(sbatch --parsable -p lowpr $NODEOPT -c 2 -t 6:00:00 -d afterok$ALL${3:+:$3} -J v5rep -o $L/report_%j.out $S $NQ v5_report.py)
echo "report $rep" >> $L/jobs.txt
tail -14 $L/jobs.txt
