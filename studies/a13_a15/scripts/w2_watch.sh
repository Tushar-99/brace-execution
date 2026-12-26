#!/bin/bash
# W2 monitor: every 2 minutes, write the status of every W2 job to logs/W2/STATUS.txt; when a pool ends with failed tasks,
# resubmit its task file once (run_eval skips finished outputs, so only missing ones run). Ends when no W2 job is
# queued or running. Light: squeue, grep and sbatch only.
A=/wd/users/s24124/BRACE_v2/review_A13; cd $A || exit 1
XC=$(cat logs/X1/exclude_nodes.txt); ST=logs/W2/STATUS.txt
declare -A RETRIED
while true; do
  q=$(squeue -u $USER -h -o "%i %j %T %M" 2>/dev/null) || { sleep 60; continue; }   # transient SLURM error: retry
  jobs=$(echo "$q" | grep -E " (w2|u25)")
  {
    echo "W2 status $(date '+%F %T')"
    echo "$jobs" | awk 'NF{print}' | sort -k2
    echo "task exits: $(grep -h 'task exit' logs/W2/pool*_*.out logs/W2/u25*_*.out 2>/dev/null | awk '{print $5}' | sort | uniq -c | tr '\n' ' ')"
    echo "dev outputs: $(ls out/W2/*/ out/W2K/*/ 2>/dev/null | grep -c parquet)  U25 sell: $(ls out/W2U/rp_u25/ 2>/dev/null | grep -c parquet)  U25 buy: $(ls out/W2U/rp_u25_buy/ 2>/dev/null | grep -c parquet)"
  } > $ST
  # retry failed tasks of finished pools (once per pool log)
  for f in logs/W2/pool*_*.out logs/W2/u25base_*.out logs/W2/u25buy_*.out; do
    [ -f "$f" ] || continue
    grep -q "pool done" "$f" || continue
    grep -q "task exit [1-9]" "$f" || continue
    [ -n "${RETRIED[$f]}" ] && continue
    tf=$(head -1 "$f" | awk '{print $5}')
    [ -f "$tf" ] || continue
    case "$f" in *poolk_*) ex=",W2_KAPPA=22.307110982755333";; *) ex="";; esac
    j=$(sbatch --parsable -p lowpr -x "$XC" -c 12 -t 1-00:00:00 -J w2retry -o logs/W2/pool_retry_%j.out \
        --export=ALL,EVAL_SCRIPT=w2_eval.py,POOL_LOGS=$A/logs/W2$ex scripts/run_pool3.sbatch "$tf" 6)
    RETRIED[$f]=$j
    echo "$(date '+%F %T') retry $tf after failures in $f -> job $j" >> logs/W2/RETRIES.txt
  done
  [ -z "$(echo "$jobs" | awk 'NF')" ] && { echo "$(date '+%F %T') no W2 jobs left" >> $ST; break; }
  sleep 120
done
cat $ST; cat logs/W2/RETRIES.txt 2>/dev/null
