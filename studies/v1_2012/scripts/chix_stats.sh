#!/bin/bash
# Per-symbol activity and consistency counters for every CHI-X Canada day (tools/chix_filter -stats).
#   sbatch -p week -x <gpu nodes> -c 4 -t 02:00:00 -J chix-stats -o logs/chix_stats_%j.out scripts/chix_stats.sh
cd /wd/users/s24124/BRACE; mkdir -p data/chix/stats
ls data/raw/chix/*.CXC.chixmd.gz | xargs -P 4 -I{} bash -c 'f={}; d=$(basename $f | cut -c1-8); d=${d:4:4}${d:0:2}${d:2:2}
  t0=$(date +%s); zcat $f | tools/chix_filter -stats > /dev/null 2> data/chix/stats/$d.tsv; echo "$d $(( $(date +%s)-t0 ))s $(head -1 data/chix/stats/$d.tsv)"'
echo CHIX_STATS_DONE
