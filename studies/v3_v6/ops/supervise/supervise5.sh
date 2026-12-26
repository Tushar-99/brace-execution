#!/bin/bash
# UrgencyBench supervisor v5 (25 Dec: tries other pool names when /wd refuses one; AVX-only nodes n101-n112 excluded, amendment 6; new jobs only for open lines; detached on n65; light; lives on the NFS home disk). Keeps the CPU pool fed until
# every run of every task exists (in out/BENCH or the fallback folder).
V3=/wd/users/s24124/brace_v3; P=$V3/logs/v6/packs; J=$V3/code/scripts/v3/ub_pool_cpu.sbatch
S=/users/home/s24124/ub_fallback/supervise; LOG=$S/supervise.log; cd $S || exit 1
export PYTHONPATH=$V3/code/src:/wd/users/s24124/BRACE_v2/review_A13/scripts:$V3/code/scripts/v3
NJ=24; ROUND_MAX=10
say() { echo "$(date '+%F %T') $*" >> $LOG; }
[ -f $S/pools.txt ] || echo poolB > $S/pools.txt
say "start (supervisor v5), pools: $(tr '\n' ' ' < $S/pools.txt)"
while true; do
  POOL=$(tail -n 1 $S/pools.txt); CL=${POOL}_claims; LG=${POOL}_logs
  total=$(grep -c . $P/$POOL.txt 2>/dev/null || echo -1)
  rcs=$(ls $P/$LG 2>/dev/null | grep -c '\.rc$'); claimed=$(ls $P/$CL 2>/dev/null | grep -c '^[0-9]*$')
  # lines a new job could start: neither claimed nor finished
  open=$(comm -23 <(seq 1 $total | sort) <( (ls $P/$CL 2>/dev/null | grep '^[0-9]*$'; ls $P/$LG 2>/dev/null | grep '\.rc$' | sed 's/\.rc$//') | sort -u) | wc -l)
  run=$(squeue -u s24124 -h -n ubPool 2>/dev/null | wc -l); pend=$(squeue -u s24124 -h -n ubPool -t PD 2>/dev/null | wc -l)
  say "pool $POOL: $rcs/$total lines finished, $claimed claimed, $open open; ubPool jobs $run ($pend pending)"
  if [ "$total" -gt 0 ] && [ "$pend" -eq 0 ] && [ "$run" -lt "$NJ" ]; then
    if [ "$open" -gt 0 ]; then
      m=$(( NJ - run )); [ "$m" -gt "$open" ] && m=$open
      for i in $(seq 1 $m); do
        j=$(sbatch --parsable -c 12 -x n101,n102,n103,n105,n106,n107,n108,n109,n112,n154,n177 -J ubPool -o /tmp/ubpool_%j.out $J $P/$POOL.txt $P/$CL $P/$LG 12 2>&1); say "submitted $j ($POOL)"
      done
    else
      k=$(grep -c . $S/pools.txt); [ "$k" -ge "$ROUND_MAX" ] && { say "stop: $ROUND_MAX pools"; exit 0; }
      NEW=pool_r$((k + 1))
      (cd $V3/code/scripts/v3 && timeout 1500 /wd/users/s24124/BRACE/.venv/bin/python ub_gpu_pool.py $S/$NEW.raw CRYPTO NQ NQ-HO40 IEX-25 IEX-26 PSX BX CHIX >> $LOG 2>&1)
      if [ -f $S/$NEW.raw ]; then
        nraw=$(grep -c . $S/$NEW.raw)
        if [ "$nraw" -eq 0 ] && [ "$run" -eq 0 ]; then say "ALL RUNS COMPLETE"; touch $S/ALL_RUNS_COMPLETE; exit 0; fi
        timeout 600 python3 $S/tail_pool.py $S/$NEW.txt $S/$NEW.raw $(cat $S/pools.txt) >> $LOG 2>&1
        n=$(grep -c . $S/$NEW.txt 2>/dev/null || echo 0)
        if [ "$n" -gt 0 ]; then
          # some names hash to the down brick of /wd: try other suffixes (pool_r5, pool_r5b, ...)
          made=""
          for sfx in "" b c d e f g h; do N=$NEW$sfx
            if mkdir -p $P/${N}_claims $P/${N}_logs 2>/dev/null && cp $S/$NEW.txt $P/$N.txt 2>/dev/null && [ -d $P/${N}_claims ] && [ -d $P/${N}_logs ] && cmp -s $S/$NEW.txt $P/$N.txt; then made=$N; break; fi
          done
          if [ -n "$made" ]; then echo $made >> $S/pools.txt; say "new pool $made: $n lines"; else say "could not make $NEW folders (file system); retry next round"; fi
          rm -f $S/$NEW.raw $S/$NEW.txt
        else
          say "nothing new to start ($nraw lines unfinished, all running)"; rm -f $S/$NEW.raw $S/$NEW.txt
        fi
      else
        say "ub_gpu_pool.py failed; retry next round"
      fi
    fi
  fi
  sleep 600
done
