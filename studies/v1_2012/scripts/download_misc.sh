#!/bin/bash
# Smaller free sets:  setsid nohup scripts/download_misc.sh bxpsx|iex_sample >> logs/misc_download.log 2>&1 &
#   bxpsx      : Nasdaq BX and PSX ITCH 5.0 sample days (9 each, 2018-12 .. 2020-01)  -> data/itch/raw_bx, raw_psx
#   iex_sample : one day of IEX DEEP+ (order-by-order) and DEEP, to build and check a parser -> data/raw/iex
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
get() {   # get URL DEST [racing]: resumable; with "racing", slow connections are dropped (Nasdaq server)
  u=$1; d=$2
  want=$(curl -sI --max-time 30 "$u" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
  for try in $(seq 1 500); do
    have=$(stat -c %s "$d" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "$(date '+%F %T') OK $(basename "$d") $have"; return 0; fi
    if [ "$3" = racing ]; then curl -s -C - --connect-timeout 30 --speed-limit 1500000 --speed-time 10 "$u" -o "$d"
    else curl -s -L -C - --connect-timeout 30 "$u" -o "$d"; fi
    sleep 2
  done
  echo "$(date '+%F %T') FAILED $u"
}
case $1 in
bxpsx)
  for x in "BX raw_bx" "PSX raw_psx"; do
    set -- $x; ex=$1; dir=$ROOT/data/itch/$2; mkdir -p "$dir"
    for d in 20181228 20190130 20190327 20190530 20190730 20190830 20191030 20191230 20200130; do
      get "https://emi.nasdaq.com/ITCH/Nasdaq%20$ex%20ITCH/$d.${ex}_ITCH_50.gz" "$dir/$d.${ex}_ITCH_50.gz" racing
    done
  done
  echo "$(date '+%F %T') BXPSX_DONE" ;;
iex_sample)
  dir=$ROOT/data/raw/iex; mkdir -p "$dir"
  for feed in DPLS1.0 DEEP1.0; do
    get "https://www.googleapis.com/download/storage/v1/b/iex/o/data%2Ffeeds%2F20261110%2F20261110_IEXTP1_$feed.pcap.gz?alt=media" "$dir/20261110_IEXTP1_$feed.pcap.gz"
  done
  echo "$(date '+%F %T') IEX_SAMPLE_DONE" ;;
esac
