#!/bin/bash
# 25 Dec: when the 3 redo jobs (scan 3) end, check all 11,109 runs exist, then submit final scoring:
# per-task IEX-26 and NQ-HO40 (results/pertask) and the full ub_score.py run (results/UB_results.json).
LOG=/users/home/s24124/ub_fallback/supervise/after_redo.log; say() { echo "$(date '+%F %T') $*" >> $LOG; }
say start
while [ -n "$(squeue -h -j 198719,198720,198721 2>/dev/null)" ]; do sleep 120; done
for j in 198719 198720 198721; do say "$j: $(tail -1 /users/home/s24124/ub_fallback/runs/helpers/$j.out)"; done
cd /wd/users/s24124/brace_v3 || exit 1
p=$(PYTHONPATH=code/src:/wd/users/s24124/BRACE_v2/review_A13/scripts:code/scripts/v3 timeout 1200 /wd/users/s24124/BRACE/.venv/bin/python code/scripts/v3/ub_progress.py 2>&1 | tail -1)
say "progress: $p"
case "$p" in *"[11109, 11109]"*) ;; *) say "not complete; no scoring submitted"; exit 1;; esac
X=$(cat /users/home/s24124/ub_fallback/runs/helpers/exclude.txt); R=/users/home/s24124/ub_fallback/results
for t in IEX-26 NQ-HO40; do
  j=$(UB_RESULTS=$R/pertask/UB_results_$t.json sbatch --parsable -p lowpr -c 4 -x $X -t 2-00:00:00 -J ubScoreT -o $R/pertask/score_${t}_%j.out code/scripts/v3/v3.sbatch /wd/users/s24124/brace_v3/roots/bx_v6/markets/bxv6 ub_score.py $t); say "submitted $t $j"
done
j=$(UB_RESULTS=$R/UB_results.json sbatch --parsable -p lowpr -c 4 -x $X -t 2-00:00:00 -J ubScore -o $R/score_all_%j.out code/scripts/v3/v3.sbatch /wd/users/s24124/brace_v3/roots/bx_v6/markets/bxv6 ub_score.py); say "submitted full $j"
