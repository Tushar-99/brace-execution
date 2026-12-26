#!/bin/bash
# IEX DEEP+ filter half of the IEX pipeline (see scripts/iex_fetch.sh): take each fully downloaded day from
# data/iex/stage, keep the order-book messages of the symbols below with tools/iex_filter (40-byte records for
# tools/itch_to_lobster.py --epoch), zstd-compress them to data/iex/deepplus/<day>.bin.zst and delete the raw file.
# A day counts as done only if gzip (CRC and length check), the filter and zstd all exit 0. Exits when the fetcher
# has finished and nothing is left to filter.
#   sbatch -p week -x n66,n69,n70,n71,n72,n74,n75,n76,n77,n78,n79,n83,n84 -c 6 -t 4-00:00:00 -J iex-filter \
#          -o logs/iex_filter_%j.out scripts/iex_filter_worker.sh
ROOT=/wd/users/s24124/BRACE
OUT=$ROOT/data/iex/deepplus; ST=$ROOT/data/iex/stage; mkdir -p "$OUT" "$ST"
SYMS="AAPL ADBE AMD AMZN AVGO CMCSA COST CSCO META GOOG GOOGL INTC MSFT MU NFLX NVDA PEP PYPL QCOM SBUX TSLA SPY QQQ IWM JPM BAC XOM CVX JNJ PG KO WMT V DIS"
echo "$SYMS" | tr ' ' '\n' > "$OUT/_symbols.txt"   # record symbol index = line number - 1
export ROOT OUT ST SYMS JOB=${SLURM_JOB_ID:-manual}
for c in "$ST"/.claim_*; do [ -d "$c" ] || continue; j=$(cat "$c/job" 2>/dev/null)   # claims of dead jobs
  squeue -h -j "$j" 2>/dev/null | grep -q . || rm -rf "$c"; done
filter_day() {
  f=$1; d=$(basename "$f" .pcap.gz); o=$OUT/$d.bin.zst
  mkdir "$ST/.claim_$d" 2>/dev/null || return 0; echo "$JOB" > "$ST/.claim_$d/job"
  t0=$(date +%s)
  gzip -dc "$f" | "$ROOT/tools/iex_filter" $SYMS 2> "$OUT/$d.log" | zstd -3 -q -T2 -f -o "$o.part"
  ps="${PIPESTATUS[*]}"
  if [ "$ps" = "0 0 0" ] && grep -q '^PACKETS' "$OUT/$d.log"; then
    mv -f "$o.part" "$o"
    echo "$d $(stat -c %s "$f") $(stat -c %s "$o") $(( $(date +%s) - t0 ))s $(grep '^PACKETS' "$OUT/$d.log")" > "$OUT/$d.done"
    rm -f "$f"; echo "$(date '+%F %T') OK $d out=$(stat -c %s "$o") $(( $(date +%s) - t0 ))s"
  else
    rm -f "$o.part"; echo "$(date '+%F %T') BAD $d pipestatus=$ps (raw file kept as $f.bad)"; mv -f "$f" "$f.bad"
  fi
  rm -rf "$ST/.claim_$d"
}
export -f filter_day
echo "$(date '+%F %T') iex-filter start on $(hostname)"
while :; do
  ls "$ST"/*.pcap.gz 2>/dev/null | head -2 | xargs -r -P 2 -I{} bash -c 'filter_day {}'
  if ! ls "$ST"/*.pcap.gz >/dev/null 2>&1; then
    [ -f "$ST/_fetch_finished" ] && break
    sleep 60
  fi
done
echo "$(date '+%F %T') IEX_FILTER_END done=$(ls "$OUT"/*.done 2>/dev/null | wc -l)"
