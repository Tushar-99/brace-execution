#!/bin/bash
# v3 W1c dev phase (PLAN_V3_W1c.md, Selection): pilot -> 6 dev trainings (ft, pr x seeds 0-2, 200 iterations) ->
# validation evaluations of every snapshot (25..200) on dv_val (h = 0), and of the schedules (TWAP, AC grid).
#   bash submit_w1c_dev.sh DEPENDENCY_JOBIDS(colon-separated: windows + train-half tables + val tables)
set -euo pipefail
DEP=$1
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
W=$V/roots/w1c
S=$V/code/scripts/v3/v3.sbatch
X='n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]'
L=$V/logs/w1c_jobs.txt
SP=$W/dv_val_spec.json
DW=$W/deep/deepwin_dv_val_2048.npz
cd "$V"
mkdir -p trained/links/policies
for arm in ft pr; do for s in 0 1 2 3 4 5 6 7 8 9; do for it in 25 50 75 100 125 150 175 200; do
  ln -sfn $W/checkpoints/policies/w1c_${arm}_s${s}_it${it}.pt trained/links/policies/w1c_${arm}_s${s}_it${it}.pt
done; done; done
echo "# $(date '+%F %T') submit_w1c_dev.sh dep=$DEP" >> $L
p=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 4:00:00 -d afterok:$DEP -J w1c_pilot -o logs/w1c_pilot_%j.out $S $W train_w1c.py ft 0 --pilot 2)
echo "pilot $p" >> $L
v=$(sbatch --parsable -p lowpr -x "$X" -c 2 -t 1-00:00:00 -d afterok:$DEP -J w1c_vsch -o logs/w1c_val_sched_%j.out $S $W \
    eval_deep.py W1c $SP run:twap@qrr_s0,ac:0.5,ac:1,ac:2,ac:3,ac:4,ac:6 --half-life 0 --B 2048 --deepwin $DW)
echo "val schedules $v" >> $L
for arm in ft pr; do for s in 0 1 2; do
  t=$(sbatch --parsable -p lowpr -x "$X" -c 4 -t 4-00:00:00 -d afterok:$p -J w1c_${arm}$s -o logs/w1c_train_${arm}_s${s}_%j.out $S $W train_w1c.py $arm $s)
  pols=$(for it in 25 50 75 100 125 150 175 200; do printf "trun:w1c_${arm}_s${s}_it${it},"; done)
  e=$(sbatch --parsable -p lowpr -x "$X" -c 2 -t 1-00:00:00 -d afterok:$t -J w1c_v${arm}$s -o logs/w1c_val_${arm}_s${s}_%j.out $S $W \
      eval_deep.py W1c $SP ${pols%,} --half-life 0 --B 2048 --deepwin $DW)
  echo "dev $arm s$s train $t val $e" >> $L
done; done
tail -n 10 $L
