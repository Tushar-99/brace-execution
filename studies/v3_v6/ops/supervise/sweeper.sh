#!/bin/bash
# Until the pool jobs started before 24 Dec 16:00 (old ub_eval.py in memory) are gone: every 15 min, stop (TERM) any poolB
# line whose log ends in the OLD write-retry loop, so the pool job reruns it with the new ub_eval.py (fallback folder).
P=/wd/users/s24124/brace_v3/logs/v6/packs; LOG=/users/home/s24124/ub_fallback/supervise/sweeper.log; cd /tmp
OLD="194192 194193 194194 194196 194197 194198 194199 194200 194201 194202 194203 194204 194205 194206 194207 194208 194210 194211 194212"
while true; do
  alive=$(squeue -u s24124 -h -o %A | grep -cxF -f <(tr ' ' '\n' <<< "$OLD"))
  [ "$alive" -eq 0 ] && { echo "$(date '+%F %T') no old pool jobs left; exit" >> $LOG; exit 0; }
  for k in $(seq 1 498); do
    [ -f $P/poolB_logs/$k.rc ] && continue; [ -f $P/poolB_claims/$k ] || continue
    l=$(tail -n 1 $P/poolB_logs/$k.out 2>/dev/null)
    case "$l" in *"write failed ("*"), retry in 30 s"*)
      j=$(cut -d' ' -f1 $P/poolB_claims/$k); grep -qw "$j" <<< "$OLD" || continue
      n=$(grep -c "write failed (" <(tail -n 4 $P/poolB_logs/$k.out)); [ "$n" -lt 3 ] && continue   # 3 in a row: name on the down brick
      args=$(sed -n ${k}p $P/poolB.txt | cut -d' ' -f2-)
      r=$(timeout 150 srun --jobid=$j --overlap -n1 -c1 --chdir=/tmp bash -c "ps -u s24124 -o pid=,args= | grep -F 'python -u $args' | grep -v grep | awk '{print \$1}' | xargs -r kill -TERM && echo ok" 2>&1 < /dev/null | tail -1)
      echo "$(date '+%F %T') line $k job $j ($args): $r" >> $LOG;;
    esac
  done
  sleep 900
done
