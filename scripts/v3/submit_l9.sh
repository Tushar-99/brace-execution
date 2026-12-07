#!/bin/bash
# v3 L9 (PLAN_V3_amend4.md, amend5.md): evaluate the 10 equal-budget policies (trained on CPU in roots/cpu_main) on the
# fresh days: registered replay (T14, exp L9) and the real deep book at h = 0 (W1, descriptive). Each pair of seeds
# runs after its two trainings succeed (afterok). Usage: submit_l9.sh "JOB_s0 JOB_s1 ... JOB_s9"
cd /wd/users/s24124/brace_v3 || exit 1
read -r -a TJ <<< "$1"; [ ${#TJ[@]} -eq 10 ] || { echo "need 10 training job ids"; exit 1; }
# eval harness reads trun:<rid> from trained/links/policies; load_policy takes the prior from the target's root
# (roots/cpu_main/checkpoints/prior.pt -> the v2 prior)
for s in 0 1 2 3 4 5 6 7 8 9; do
  ln -sfn /wd/users/s24124/brace_v3/roots/cpu_main/checkpoints/policies/stack@qr_eqb_s$s.pt trained/links/policies/stack@qr_eqb_s$s.pt
done
S=code/scripts/v3/v3.sbatch; R=$(readlink -f roots/fresh_v3); SF=/wd/users/s24124/BRACE_v2/review_A13/tasks/rp_fresh_spec.json
DW=$(readlink -f roots/fresh_deep/deepwin_rp_fresh_4096.npz)
X="n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]"; J=logs/jobs_l9.txt
for a in 0 2 4 6 8; do b=$((a + 1))
  g="trun:stack@qr_eqb_s$a,trun:stack@qr_eqb_s$b"; dep="--dependency=afterok:${TJ[$a]}:${TJ[$b]}"
  echo "L9 $(sbatch --parsable $dep -p lowpr -x "$X" -J v3l9 -o logs/l9_reg_%j.out $S $R eval_reg.py L9 rp_fresh "$g" --spec-json $SF --B 4096) $g" >> $J
  echo "W1h0 $(sbatch --parsable $dep -p lowpr -x "$X" -J v3l9_w1 -o logs/l9_w1_%j.out $S $R eval_deep.py W1 $SF "$g" --half-life 0 --B 4096 --deepwin $DW) $g" >> $J
done
cat $J
