#!/bin/bash
#SBATCH -J brace_itch
#SBATCH -p day
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_itch_%j.out
# Convert every downloaded Nasdaq ITCH day (data/itch/raw) to LOBSTER-format books (data/itch/lobster), 3 days at a
# time. Waits for each file's "OK" line in logs/itch_download.log; skips days already converted.
#   sbatch scripts/itch_convert.sh
cd /wd/users/s24124/BRACE || exit 1
SYMS="AAPL AMZN GOOG INTC MSFT NVDA TSLA META FB AMD NFLX CSCO QCOM MU ADBE PYPL AVGO COST PEP CMCSA SBUX"
export SYMS
one() {
  f=$1; d=$2
  out=data/itch/lobster; mkdir -p $out data/itch/tmp
  [ -f $out/_done_$d ] && { echo "$(date +%T) skip $d"; return 0; }
  until grep -q "OK $f " logs/itch_download.log; do sleep 60; done
  gzip -t data/itch/raw/$f || { echo "$(date +%T) CORRUPT $f"; return 1; }
  zcat data/itch/raw/$f | tools/itch_filter $SYMS > data/itch/tmp/$d.bin 2> $out/filter_$d.log || return 1
  .venv/bin/python tools/itch_to_lobster.py data/itch/tmp/$d.bin $d $out $SYMS > $out/rebuild_$d.log 2>&1 || { echo "$(date +%T) FAILED $d"; return 1; }
  rm -f data/itch/tmp/$d.bin; touch $out/_done_$d
  echo "$(date +%T) DONE $d $(grep -c rows $out/rebuild_$d.log) symbols"
}
export -f one
echo "itch convert $(hostname) $(date '+%F %T')"
xargs -P 3 -L 1 bash -c 'one $0 $1' <<'LIST'
S121225-v50.txt.gz 2025-12-12
S121125-v50.txt.gz 2025-12-11
S121025-v50.txt.gz 2025-12-10
S120925-v50.txt.gz 2025-12-09
S120825-v50.txt.gz 2025-12-08
S061226-v50.txt.gz 2026-06-12
S112825-v50.txt.gz 2025-11-28
itch50_05_18.gz 2026-05-18
itch50_05_15.gz 2026-05-15
S081321-v50.txt.gz 2021-08-13
S071321-v50.txt.gz 2021-07-13
01302020.NASDAQ_ITCH50.gz 2020-01-30
12302019.NASDAQ_ITCH50.gz 2019-12-30
10302019.NASDAQ_ITCH50.gz 2019-10-30
S101819-v50.txt.gz 2019-10-18
08302019.NASDAQ_ITCH50.gz 2019-08-30
07302019.NASDAQ_ITCH50.gz 2019-07-30
03272019.NASDAQ_ITCH50.gz 2019-03-27
01302019.NASDAQ_ITCH50.gz 2019-01-30
05302019.NASDAQ_ITCH50.gz 2019-05-30
LIST
echo "ITCH_CONVERT_DONE $(date '+%F %T') $(ls data/itch/lobster/_done_* 2>/dev/null | wc -l) days"
