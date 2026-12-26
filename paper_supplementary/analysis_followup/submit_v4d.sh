#!/bin/bash
# v4d (PLAN_V4d_stress.md + amend1): code-check compare, 145 evaluation shards, report. Usage: submit_v4d.sh CHECKJOBS MIRRORJOBS
cd /wd/users/s24124/brace_v3 || exit 1
X='n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]'; S=code/scripts/v3/v3.sbatch
U=/wd/users/s24124/brace_v3/roots/u25_v3; F=/wd/users/s24124/brace_v3/roots/fresh_v3
CK=$1; declare -A MJ; for kv in $2; do MJ[${kv%%:*}]=${kv##*:}; done
cmp=$(sbatch --parsable -p lowpr -x $X -c 2 -t 1:00:00 -d afterok:$CK -J v4d_cmp -o logs/v4d/check_compare_%j.out $S $U \
      v4d_check.py rp_u25 run:twap@qrr_s0 trun:ov_twap_snes_s3 cloneG:ov_twap_snes_s3)
echo "# $(date '+%F %T') submit_v4d.sh"; echo "check compare $cmp"
ALL=""
for pair in "flat:rp_u25 rp_u25b rp_u25c" "h60:rp_u25 rp_u25b rp_u25c" "buy:rp_u25 rp_u25b rp_u25c" \
            "flat:rp_fresh rp_fresh2 rp_fresh3 rp_fresh4" "buy:rp_fresh rp_fresh2 rp_fresh3 rp_fresh4" \
            "thin:rp_u25 rp_u25b rp_u25c" "thick:rp_u25 rp_u25b rp_u25c" "h10:rp_u25 rp_u25b rp_u25c" \
            "hinf:rp_u25 rp_u25b rp_u25c"; do
  st=${pair%%:*}
  for d in ${pair#*:}; do
    case $d in rp_u25*) R=$U;; *) R=$F;; esac
    dep="afterok:$cmp"; [ "$st" = buy ] && dep="$dep:${MJ[$d]}"
    ids=""
    for k in 0 1 2 3 4; do
      j=$(sbatch --parsable -p lowpr -x $X -c 2 -t 12:00:00 -d $dep -J v4d_${st}_${d#rp_}_$k -o logs/v4d/eval_${st}_${d}_k${k}_%j.out $S $R v4d_eval.py $st $d $k 5)
      ids="$ids $j"; ALL="$ALL:$j"
    done
    echo "$st $d$ids"
  done
done
rep=$(sbatch --parsable -p lowpr -x $X -c 4 -t 6:00:00 -d afterok$ALL -J v4d_rep -o logs/v4d/report_%j.out $S $U v4d_report.py)
echo "report $rep"
