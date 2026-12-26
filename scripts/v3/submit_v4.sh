#!/bin/bash
# v4 (PLAN_V4_overlay.md): 10 X-A trainings (MMM + SNES, roots/cpu_main), 10 X-B trainings (TWAP + SNES, roots/w1c),
# the test evaluations (v4_final.sbatch) and the analysis (ptests.py t18), all on the CPU cluster.
#   bash submit_v4.sh            (after the smoke runs and xbcheck passed)
set -euo pipefail
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
cd "$V"
S=code/scripts/v3/v3.sbatch
X='n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]'
L=logs/v4/jobs.txt
python3 -c "import json,sys; sys.exit(0 if json.load(open('out/V4/xb_base_check.json'))['identical_1e-4'] else 1)"
exec 9>logs/v4/submit.lock
flock 9
echo "# $(date '+%F %T') submit_v4.sh" >> $L
mkdir -p trained/links/policies
xa=() xb=()
for s in 0 1 2 3 4 5 6 7 8 9; do
  ln -sfn $V/roots/cpu_main/checkpoints/policies/ov_mmm_snes_s$s.pt trained/links/policies/ov_mmm_snes_s$s.pt
  ln -sfn $V/roots/w1c/checkpoints/policies/ov_twap_snes_s$s.pt trained/links/policies/ov_twap_snes_s$s.pt
  a=$(sbatch --parsable -p lowpr -x "$X" -c 2 -t 2-00:00:00 -J v4xa$s -o logs/v4/xa_s${s}_%j.out \
      $S $V/roots/cpu_main train_overlay.py xa $s)
  b=$(sbatch --parsable -p lowpr -x "$X" -c 8 -t 3-00:00:00 -J v4xb$s -o logs/v4/xb_s${s}_%j.out \
      $S $V/roots/w1c train_overlay.py xb $s)
  xa+=($a) xb+=($b)
  echo "train xa s$s $a xb s$s $b" >> $L
done
ea=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 1-00:00:00 --array=0-4 -d afterok:$(IFS=:; echo "${xa[*]}") \
     -J v4ev_xa -o logs/v4/final_%A_%a.out code/scripts/v3/v4_final.sbatch)
eb=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 1-00:00:00 --array=5-8 -d afterok:$(IFS=:; echo "${xb[*]}") \
     -J v4ev_xb -o logs/v4/final_%A_%a.out code/scripts/v3/v4_final.sbatch)
r=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 2:00:00 -d afterok:$ea:$eb -J v4report -o logs/v4/report_%j.out \
    $S $V/roots/fresh_v3 ptests.py t18)
echo "eval xa $ea eval xb $eb report $r" | tee -a $L
