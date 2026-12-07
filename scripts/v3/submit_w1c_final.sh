#!/bin/bash
# v3 W1c final phase (PLAN_V3_W1c.md, Selection + Test), run once after out/W1c/selection.json is written:
#  seeds 3-9 of the chosen arm trained with the same code and schedule (--iters 200) and stopped at the chosen
#  iteration; seeds 0-2 are the dev runs' snapshots at that iteration. Each seed is then evaluated on the fresh days:
#  the real 10-level book (W1 setting of T1) at h = 0 (T15-T17), 10 s, 60 s, inf, and the 3-level registered replay.
set -u
V=/wd/users/s24124/brace_v3
W=$V/roots/w1c
cd $V || exit 1
SEL=out/W1c/selection.json
[ -f $SEL ] || { echo "no selection.json"; exit 1; }
ARM=$(python3 -c "import json;print(json.load(open('$SEL'))['arm'])")
IT=$(python3 -c "import json;print(json.load(open('$SEL'))['iteration'])")
S=code/scripts/v3/v3.sbatch; R=$(readlink -f roots/fresh_v3); SF=/wd/users/s24124/BRACE_v2/review_A13/tasks/rp_fresh_spec.json
DW=$(readlink -f roots/fresh_deep/deepwin_rp_fresh_4096.npz)
X="n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]"; L=logs/w1c_jobs.txt
echo "# $(date '+%F %T') submit_w1c_final.sh arm=$ARM iteration=$IT" >> $L
for s in 0 1 2 3 4 5 6 7 8 9; do
  P=trun:w1c_${ARM}_s${s}_it${IT}
  ln -sfn $W/checkpoints/policies/w1c_${ARM}_s${s}_it${IT}.pt trained/links/policies/w1c_${ARM}_s${s}_it${IT}.pt
  dep=""
  if [ $s -ge 3 ] && [ ! -f $W/checkpoints/policies/w1c_${ARM}_s${s}_it${IT}.pt ]; then   # else: the early full run's snapshot
    t=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 4-00:00:00 -J w1c_${ARM}$s -o logs/w1c_train_${ARM}_s${s}_%j.out $S $W \
        train_w1c.py $ARM $s --iters 200 --stop $IT)
    echo "final $ARM s$s train $t" >> $L
    dep="-d afterok:$t"
  fi
  for h in 0 10 60 inf; do
    e=$(sbatch --parsable $dep -p lowpr -x "$X" -c 2 -t 2-00:00:00 -J w1c_t${h}_$s -o logs/w1c_test_h${h}_s${s}_%j.out $S $R \
        eval_deep.py W1 $SF $P --half-life $h --B 4096 --deepwin $DW)
    echo "test W1 h$h $P $e" >> $L
  done
  e=$(sbatch --parsable $dep -p lowpr -x "$X" -c 2 -t 1-00:00:00 -J w1c_reg_$s -o logs/w1c_test_reg_s${s}_%j.out $S $R \
      eval_reg.py W1c rp_fresh $P --spec-json $SF --B 4096)
  echo "test reg $P $e" >> $L
done
ACV=$(python3 -c "import json;print(json.load(open('$SEL'))['ac_val']['policy'])")
for h in 0 10 60 inf; do                       # AC-val on the fresh deep book if not evaluated in W1 already
  if [ ! -f out/W1/rp_fresh/h$h/$ACV.parquet ]; then
    e=$(sbatch --parsable -p lowpr -x "$X" -c 2 -t 1-00:00:00 -J w1c_acv$h -o logs/w1c_test_acv_h${h}_%j.out $S $R \
        eval_deep.py W1 $SF $ACV --half-life $h --B 4096 --deepwin $DW)
    echo "test W1 h$h $ACV $e" >> $L
  fi
done
tail -n 60 $L
