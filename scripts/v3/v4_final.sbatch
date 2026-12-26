#!/bin/bash
# v4 (PLAN_V4_overlay.md) test evaluations, one condition per array task; the comparator runs in the same job as the
# ten overlay policies (same episodes). Tasks 0-4 need the X-A policies, tasks 5-8 the X-B policies.
#   0 T18  fresh days, registered replay (3-level), selling        X-A + MMM
#   1 T19  untouched 2025 days, selling                              X-A + MMM
#   2      fresh days, buying (price-mirrored)       descriptive    X-A + MMM
#   3      2025 days, buying                         descriptive    X-A + MMM
#   4      fresh days, real 10-level book, h = 0     descriptive    X-A + MMM
#   5 T20  fresh days, real 10-level book, h = 0                    X-B + TWAP
#   6-8    real book at h = 10 s, 60 s, inf         descriptive    X-B + TWAP
set -euo pipefail
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
cd "$V"
S=code/scripts/v3/v3.sbatch
T=/wd/users/s24124/BRACE_v2/review_A13/tasks
SF=$T/rp_fresh_spec.json
DW=$V/roots/fresh_deep/deepwin_rp_fresh_4096.npz
xa="mmm:3$(for s in 0 1 2 3 4 5 6 7 8 9; do printf ",trun:ov_mmm_snes_s$s"; done)"
xb="run:twap@qrr_s0$(for s in 0 1 2 3 4 5 6 7 8 9; do printf ",trun:ov_twap_snes_s$s"; done)"
for s in 0 1 2 3 4 5 6 7 8 9; do
  case "${SLURM_ARRAY_TASK_ID:?}" in [0-4]) f=ov_mmm_snes_s$s;; *) f=ov_twap_snes_s$s;; esac
  [[ -s trained/links/policies/$f.pt ]] || { echo "missing policy $f" >&2; exit 1; }
done
case "$SLURM_ARRAY_TASK_ID" in
  0) bash $S $V/roots/fresh_v3 eval_reg.py V4 rp_fresh "$xa" --spec-json $SF --B 4096;;
  1) bash $S $V/roots/u25_v3 eval_reg.py V4 rp_u25 "$xa" --spec-json $T/w2/rp_u25.json --B 4096;;
  2) bash $S $V/roots/fresh_v3 eval_reg.py V4 rp_fresh_buy "$xa" --spec-json $T/x1/rp_fresh_buy.json --B 4096;;
  3) bash $S $V/roots/u25_v3 eval_reg.py V4 rp_u25_buy "$xa" --spec-json $T/w2/rp_u25_buy.json --B 4096;;
  4) bash $S $V/roots/fresh_v3 eval_deep.py V4D_xa $SF "$xa" --half-life 0 --B 4096 --deepwin $DW;;
  5) bash $S $V/roots/fresh_v3 eval_deep.py V4D $SF "$xb" --half-life 0 --B 4096 --deepwin $DW;;
  6) bash $S $V/roots/fresh_v3 eval_deep.py V4D $SF "$xb" --half-life 10 --B 4096 --deepwin $DW;;
  7) bash $S $V/roots/fresh_v3 eval_deep.py V4D $SF "$xb" --half-life 60 --B 4096 --deepwin $DW;;
  8) bash $S $V/roots/fresh_v3 eval_deep.py V4D $SF "$xb" --half-life inf --B 4096 --deepwin $DW;;
  *) exit 2;;
esac
