#!/bin/bash
# Convert the 22 Nasdaq Canada / CHI-X Canada days (2020-08-31 .. 2020-09-30) to LOBSTER-format books for the 20 most
# traded stocks on that venue in the sample (by executed value, data/chix/stats) plus the XIU index ETF:
# tools/chix_filter + tools/itch_to_lobster.py (time stamps are ns after midnight Toronto = New York time)
#   -> data/chix/lobster/<SYM>_<date>_lob10.npz.  Symbols with "." (BAM.A) are written with "_" -> BAM-A.
#   sbatch -p week -x <gpu nodes> -c 6 -t 12:00:00 -J chix-convert -o logs/chix_convert_%j.out scripts/chix_convert.sh
cd /wd/users/s24124/BRACE || exit 1
SYMS="XIU ABX BNS TD RY ENB SU CNQ BMO BCE TRP BAM.A CNR PPL MFC FTS T SLF SHOP CM CP"
export SYMS
one() {
  f=$1; d=$(basename $f | cut -c1-8); d=${d:4:4}-${d:0:2}-${d:2:2}
  out=data/chix/lobster; tmp=data/chix/tmp; mkdir -p $out $tmp
  [ -f $out/_done_$d ] && { echo "$(date +%T) skip $d"; return 0; }
  zcat $f | tools/chix_filter $SYMS > $tmp/$d.bin 2> $out/filter_$d.log || return 1
  .venv/bin/python tools/itch_to_lobster.py $tmp/$d.bin $d $out ${SYMS//./-} > $out/rebuild_$d.log 2>&1 || { echo "$(date +%T) FAILED $d"; return 1; }
  rm -f $tmp/$d.bin; touch $out/_done_$d
  echo "$(date +%T) DONE $d $(grep -c rows $out/rebuild_$d.log) symbols"
}
export -f one
echo "chix convert $(hostname) $(date '+%F %T')"
ls data/raw/chix/*.CXC.chixmd.gz | xargs -P 3 -I{} bash -c 'one {}'
echo "$(date '+%F %T') CHIX_CONVERT_DONE"
