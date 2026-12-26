#!/bin/bash
# Light watchdog (sleep + squeue only): retries missing X1 outputs once the clone jobs end, keeps the analysis parts'
# dependencies on the retry, and merges the X1 parts when every part is written.
A=/wd/users/s24124/BRACE_v2/review_A13; cd $A; PY=/wd/users/s24124/BRACE/.venv/bin/python; XC=$(cat logs/X1/exclude_nodes.txt)
tries=0
while true; do
  running=$(squeue -u $USER -h -o "%j" | grep -cE "^x1K|^x1C|^x1A[0-9]|^x1B")
  if [ "$running" -eq 0 ]; then
    if ! $PY scripts/check_complete.py --write tasks/x1/retry.txt > logs/ana/check.log 2>&1; then
      if [ $tries -ge 2 ]; then echo "$(date '+%F %T') still missing after 2 retries"; cat logs/ana/check.log; break; fi
      tries=$((tries+1)); n=$(grep -c . tasks/x1/retry.txt)
      j=$(sbatch --parsable -p lowpr -x "$XC" -c $((2*n>24?24:2*n)) -J x1Kretry -o logs/X1/retry_%j.out scripts/run_pool.sbatch tasks/x1/retry.txt $((n>12?12:n)))
      echo "$(date '+%F %T') retry $tries: $n missing -> job $j"
      for pj in $(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^x1a_/ {print $1}'); do scontrol update jobid=$pj dependency=afterany:$j; done
      sleep 120; continue
    fi
  fi
  if [ -s out/X1_parts/base.json ] && [ -s out/X1_parts/large.json ] && [ -s out/X1_parts/long.json ] \
     && [ -s out/X1_parts/longlarge.json ] && [ -s out/X1_parts/crypto.json ] && ! squeue -u $USER -h -o "%j" | grep -q "^x1a_"; then
    cd scripts && PYTHONPATH=/wd/users/s24124/BRACE_v2/full_implementation/src:. timeout 1500 $PY -u x1_analyze.py merge X1 > ../logs/ana/x1_merge.log 2>&1
    echo "$(date '+%F %T') merge exit $?"; tail -2 ../logs/ana/x1_merge.log; cd ..; $PY scripts/check_complete.py | tail -3; break
  fi
  for pj in $(squeue -u $USER -h -o "%i %j %T" | awk '$2 ~ /^x1a_/ && $3=="PENDING" {print $1}'); do
    r=$(squeue -h -j $pj -o "%r"); [ "$r" = "DependencyNeverSatisfied" ] && scontrol update jobid=$pj dependency="" && echo "released $pj"; done
  sleep 60
done
