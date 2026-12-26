#!/bin/bash
# Convert the Nasdaq BX and PSX ITCH 5.0 sample days (data/itch/raw_bx, raw_psx; 9 days each, 2018-12 .. 2020-01)
# to LOBSTER-format books for the 21 study symbols, with the same tools as the main Nasdaq days
# (tools/itch_filter + tools/itch_to_lobster.py)  -> data/itch_bx/lobster, data/itch_psx/lobster
#   sbatch -p week -x <gpu nodes> -c 6 -t 12:00:00 -J itch-venues -o logs/itch_venues_%j.out scripts/itch_convert_venues.sh
cd /wd/users/s24124/BRACE || exit 1
SYMS="AAPL AMZN GOOG INTC MSFT NVDA TSLA META FB AMD NFLX CSCO QCOM MU ADBE PYPL AVGO COST PEP CMCSA SBUX"
export SYMS
one() {
  v=$1; f=$2; d=$(basename $f | cut -c1-8); d=${d:0:4}-${d:4:2}-${d:6:2}
  out=data/itch_$v/lobster; tmp=data/itch_$v/tmp; mkdir -p $out $tmp
  [ -f $out/_done_$d ] && { echo "$(date +%T) skip $v $d"; return 0; }
  gzip -t $f || { echo "$(date +%T) CORRUPT $f"; return 1; }
  zcat $f | tools/itch_filter $SYMS > $tmp/$d.bin 2> $out/filter_$d.log || return 1
  .venv/bin/python tools/itch_to_lobster.py $tmp/$d.bin $d $out $SYMS > $out/rebuild_$d.log 2>&1 || { echo "$(date +%T) FAILED $v $d"; return 1; }
  rm -f $tmp/$d.bin; touch $out/_done_$d
  echo "$(date +%T) DONE $v $d $(grep -c rows $out/rebuild_$d.log) symbols"
}
export -f one
echo "itch venues convert $(hostname) $(date '+%F %T')"
{ for f in data/itch/raw_bx/*.gz; do echo bx $f; done; for f in data/itch/raw_psx/*.gz; do echo psx $f; done; } | xargs -P 3 -L 1 bash -c 'one $0 $1'
echo "$(date '+%F %T') ITCH_VENUES_DONE"
