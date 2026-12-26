#!/bin/bash
# More free crypto order-book data (no login), resumable; complete files are skipped.
#   okx       : OKX spot L2 order book, 400 levels, daily files   -> data/raw/okx/<INST>/
#   bybitspot : Bybit spot L2 (200 levels, 100 ms) + trades, daily since 2025-04-29 -> data/raw/bybit_spot/{orderbook,trades}/<SYM>/
#   setsid nohup scripts/download_crypto2.sh okx BTC-USDT ETH-USDT SOL-USDT >> logs/crypto2_download.log 2>&1 &
#   setsid nohup scripts/download_crypto2.sh bybitspot BTCUSDT ETHUSDT SOLUSDT >> logs/crypto2_download.log 2>&1 &
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fetch() {            # fetch URL DEST : skip if the size already matches; missing files are recorded once in _missing.txt
  u=$1; d=$2
  head=$(curl -sI --max-time 30 "$u" | tr -d '\r')
  code=$(echo "$head" | awk 'NR==1{print $2}')
  case $code in
    404) grep -qxF "$u" "$(dirname "$d")/_missing.txt" 2>/dev/null || echo "$u" >> "$(dirname "$d")/_missing.txt"; return 0 ;;
    200) ;;
    *) echo "HEAD $code $u"; return 1 ;;
  esac
  want=$(echo "$head" | awk 'tolower($1)=="content-length:"{print $2}')
  for try in 1 2 3 4 5 6; do
    have=$(stat -c %s "$d" 2>/dev/null || echo 0)
    [ -n "$want" ] && [ "$have" = "$want" ] && return 0
    curl -fsS -C - --connect-timeout 30 --max-time 3600 -o "$d" "$u"
    sleep 3
  done
  echo "$(date '+%F %T') FAILED $u"; return 1
}
export -f fetch
MODE=$1; shift
if [ "$MODE" = okx ]; then
  for s in "$@"; do
    out=$ROOT/data/raw/okx/$s; mkdir -p "$out"
    echo "$(date '+%F %T') okx $s start"
    d=$(date -u -d "3 days ago" +%F)
    while [ "$d" \> "2022-12-31" ]; do
      echo "https://static.okx.com/cdn/okx/match/orderbook/L2/400lv/daily/${d//-/}/$s-L2orderbook-400lv-$d.tar.gz $out/$s-L2orderbook-400lv-$d.tar.gz"
      d=$(date -u -d "$d - 1 day" +%F)
    done | xargs -P 3 -L 1 bash -c 'fetch $0 $1'
    echo "$(date '+%F %T') OKX_DONE $s $(ls $out/*.tar.gz 2>/dev/null | wc -l) files"
  done
elif [ "$MODE" = bybitspot ]; then
  for s in "$@"; do
    ob=$ROOT/data/raw/bybit_spot/orderbook/$s; tr=$ROOT/data/raw/bybit_spot/trades/$s; mkdir -p "$ob" "$tr"
    echo "$(date '+%F %T') bybit spot $s start"
    curl -s --max-time 60 "https://quote-saver.bycsi.com/orderbook/spot/$s/" | grep -o "20[0-9-]*_${s}_ob[0-9]*\.data\.zip" | sort -u > "$ob/_list.txt"
    sort -r "$ob/_list.txt" | while read f; do
      echo "https://quote-saver.bycsi.com/orderbook/spot/$s/$f $ob/$f"
      day=${f%%_*}
      echo "https://public.bybit.com/spot/$s/${s}_$day.csv.gz $tr/${s}_$day.csv.gz"
    done | xargs -P 3 -L 1 bash -c 'fetch $0 $1'
    echo "$(date '+%F %T') BYBITSPOT_DONE $s $(ls $ob/*.zip 2>/dev/null | wc -l) of $(wc -l < $ob/_list.txt) book files"
  done
fi
