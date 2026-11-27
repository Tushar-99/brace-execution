#!/bin/bash
#SBATCH -J a9_symstats
#SBATCH -N 1
#SBATCH -c 10
#SBATCH -t 0-04:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/markets/ho40/logs/symstats_%j.out
# Amendment A9a (configs/v2_prereg.yaml): per-symbol activity of the selection day (2025-11-28) and of the 8 test /
# later-test days, from the raw Nasdaq ITCH files (read only). Output markets/ho40/data/symstats/<date>.tsv
#   sbatch -p lowpr,week -x n66,n69-n72,n74-n79,n83,n84 scripts/a9_symstats.sh
F=/wd/users/s24124/BRACE_v2/full_implementation; RAW=/wd/users/s24124/BRACE/data/itch/raw; O=$F/markets/ho40/data/symstats
cd $F || exit 1
echo "a9 symstats $(hostname) $(date '+%F %T')"
one() {
  f=$1; d=$2
  [ -s $O/$d.tsv ] && { echo "$(date +%T) skip $d"; return 0; }
  zcat $RAW/$f | tools/itch_symstats > $O/$d.tsv.tmp 2> $O/$d.log && mv $O/$d.tsv.tmp $O/$d.tsv && echo "$(date +%T) DONE $d $(tail -1 $O/$d.log)"
}
export -f one; export RAW O
xargs -P 9 -L 1 bash -c 'one $0 $1' <<'LIST'
S112825-v50.txt.gz 2025-11-28
S120825-v50.txt.gz 2025-12-08
S120925-v50.txt.gz 2025-12-09
S121025-v50.txt.gz 2025-12-10
S121125-v50.txt.gz 2025-12-11
S121225-v50.txt.gz 2025-12-12
itch50_05_15.gz 2026-05-15
itch50_05_18.gz 2026-05-18
S061226-v50.txt.gz 2026-06-12
LIST
echo "all done $(date '+%F %T')"
