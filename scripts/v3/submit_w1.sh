#!/bin/bash
# v3 W1b/W4: deep-book evaluations of rp_fresh (27 policies x half-lives 0, 10, 60, inf), after deepwin passed gate G1.
cd /wd/users/s24124/brace_v3 || exit 1
DW=roots/fresh_deep/deepwin_rp_fresh_4096.npz
# optional $1: job id of deep_windows.py (afterok: the W1 jobs run only if the deep-window gate passed)
DEP=${1:+--dependency=afterok:$1}
[ -n "$DEP" ] || [ -f "$DW" ] || { echo "no deep windows"; exit 1; }
# lowpr nodes with >= 60 GB and no failures on 2 Dec (Slurm does not track memory here)
R=$(readlink -f roots/fresh_v3); X="n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176]"; SPEC=/wd/users/s24124/BRACE_v2/review_A13/tasks/rp_fresh_spec.json
GRPS=("run:twap@qrr_s0,run:ac_cal@qrr_s0,run:a9_kl@qrr_s0,mmm:3" "ac:1,ac:3,ac:6,run:stack@qr_s0" \
        "run:stack@qr_s1,run:stack@qr_s2,run:stack@qr_s3,run:stack@qr_s4" "run:stack@qr_s5,run:stack@qr_s6,run:stack@qr_s7,run:stack@qr_s8" \
        "run:stack@qr_s9,run:ppo_snes@qr_s0,run:ppo_snes@qr_s1,run:ppo_snes@qr_s2" "run:ppo_snes@qr_s3,run:ppo_snes@qr_s4,run:brace@qrr_s0,run:brace@qrr_s1" \
        "run:brace@qrr_s2,run:brace@qrr_s3,run:brace@qrr_s4")
for h in 0 10 60 inf; do for g in "${GRPS[@]}"; do
  j=$(sbatch --parsable $DEP -p lowpr -x "$X" -J v3w1_h$h -o logs/w1b_h${h}_%j.out code/scripts/v3/v3.sbatch $R eval_deep.py W1 $SPEC "$g" --half-life $h --B 4096 --deepwin $(readlink -f $DW))
  echo "h$h $j $g" >> logs/jobs_w1b.txt
done; done
wc -l logs/jobs_w1b.txt
