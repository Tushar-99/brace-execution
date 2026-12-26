#!/bin/bash
# Rebuild LOBSTER-format books from each filtered IEX DEEP+ day (data/iex/deepplus/<day>.bin.zst, written by
# scripts/iex_filter_worker.sh) with tools/itch_to_lobster.py --epoch, for the symbols in data/iex/deepplus/_symbols.txt
#   -> data/iex/lobster/<SYM>_<date>_lob10.npz. Keeps running until the filter worker has finished and every day is done.
#   sbatch -p lowpr,week -x <gpu nodes> -c 4 -t 4-00:00:00 -J iex-convert -o logs/iex_convert_%j.out scripts/iex_convert2.sh
# Several workers can run at once: a day is claimed with mkdir data/iex/lobster/.claim_<day> (holding the job id);
# claims of jobs no longer in squeue, or of this same job id (a requeue), are removed at start.
cd /wd/users/s24124/BRACE || exit 1
IN=data/iex/deepplus; OUT=data/iex/lobster; TMP=data/iex/tmp; mkdir -p $OUT $TMP
PY=/wd/users/s24124/miniconda3/envs/py_env/bin/python3.11
SYMS=$(tr '\n' ' ' < $IN/_symbols.txt)
conv() {
  d=$1; ds=${d:0:4}-${d:4:2}-${d:6:2}
  zstd -dc -q $IN/$d.bin.zst > $TMP/$d.bin || { echo "$(date '+%F %T') ZSTD_FAIL $d"; rm -f $TMP/$d.bin; return 1; }
  if $PY -I tools/itch_to_lobster.py --epoch $TMP/$d.bin $ds $OUT $SYMS > $OUT/rebuild_$ds.log 2>&1; then
    touch $OUT/_done_$ds; echo "$(date '+%F %T') DONE $ds $(grep -c rows $OUT/rebuild_$ds.log) symbols"
  else echo "$(date '+%F %T') FAILED $ds"; fi
  rm -f $TMP/$d.bin
}
JOB=${SLURM_JOB_ID:-manual}
for c in $OUT/.claim_*; do [ -d "$c" ] || continue; j=$(cat "$c/job" 2>/dev/null)
  { [ "$j" = "$JOB" ] || ! squeue -h -j "$j" 2>/dev/null | grep -q .; } && rm -rf "$c"; done
echo "$(date '+%F %T') iex-convert start on $(hostname)"
while :; do
  todo=0
  for f in $IN/*.done; do
    [ -e "$f" ] || continue; d=$(basename $f .done); ds=${d:0:4}-${d:4:2}-${d:6:2}
    [ -f $OUT/_done_$ds ] && continue
    todo=1
    mkdir $OUT/.claim_$ds 2>/dev/null || continue; echo $JOB > $OUT/.claim_$ds/job
    conv $d; rm -rf $OUT/.claim_$ds
  done
  if [ $todo = 1 ] && ! ls -d $OUT/.claim_* >/dev/null 2>&1; then :; elif [ $todo = 1 ]; then sleep 60; fi
  if [ $todo = 0 ]; then
    squeue -h -u $USER -n iex-filter | grep -q . || break
    sleep 120
  fi
done
echo "$(date '+%F %T') IEX_CONVERT_END $(ls $OUT/_done_* 2>/dev/null | wc -l) days"
