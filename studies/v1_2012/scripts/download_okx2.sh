#!/bin/bash
# OKX data found on 2026-11-14 (no login), resumable, size checked against Content-Length:
#   book   : spot L2 400-level order books from 2026-08-05 on. OKX moved them to .../orderbook/pro/L2/... (found through
#            OKX's own market-data-history API, www.okx.com/api/v5/public/market-data-history?module=4), which closes
#            the "gap" after 2026-08-04                                    -> data/raw/okx/<INST>/  (same names)
#   trades : daily trade records since 2023-01-01                          -> data/raw/okx_trades/<INST>/
#   setsid nohup scripts/download_okx2.sh book >> logs/okx2_download.log 2>&1 < /dev/null &
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
get() {   # get URL DEST : resumable; 404 recorded in _missing.txt; size checked against Content-Length
  u=$1; d=$2
  h=$(curl -sI --max-time 60 "$u" | tr -d '\r'); code=$(echo "$h" | awk 'NR==1{print $2}')
  if [ "$code" = 404 ]; then echo "$u $code" >> "$(dirname "$d")/_missing.txt"; return 0; fi
  [ "$code" = 200 ] || { echo "HEAD $code $u"; return 1; }
  want=$(echo "$h" | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  for try in 1 2 3 4 5 6; do
    have=$(stat -c %s "$d" 2>/dev/null || echo 0)
    [ -n "$want" ] && [ "$have" -gt "$want" ] && { echo "oversized local file $d"; return 1; }
    [ -n "$want" ] && [ "$have" = "$want" ] && return 0
    curl -fsS -C - --connect-timeout 30 --max-time 3600 -o "$d" "$u"; sleep 2
  done
  echo "$(date '+%F %T') FAILED $u"; return 1
}
export -f get
last=$(date -u -d "1 day ago" +%F)
case $1 in
book)
  for s in BTC-USDT ETH-USDT SOL-USDT; do
    out=$ROOT/data/raw/okx/$s; d=2026-08-05
    while [ ! "$d" \> "$last" ]; do D=${d//-/}
      echo "https://static.okx.com/cdn/okx/match/orderbook/pro/L2/400lv/daily/$D/$s-L2orderbook-400lv-$d.tar.gz $out/$s-L2orderbook-400lv-$d.tar.gz"
      d=$(date -u -d "$d + 1 day" +%F); done
  done | xargs -P 2 -L 1 bash -c 'get $0 $1'
  echo "$(date '+%F %T') OKX_BOOK_DONE" ;;
trades)
  for s in BTC-USDT ETH-USDT SOL-USDT; do
    out=$ROOT/data/raw/okx_trades/$s; mkdir -p "$out"; d=2023-01-01
    while [ ! "$d" \> "$last" ]; do D=${d//-/}
      echo "https://static.okx.com/cdn/okex/traderecords/trades/daily/$D/$s-trades-$d.zip $out/$s-trades-$d.zip"
      d=$(date -u -d "$d + 1 day" +%F); done
  done | xargs -P 2 -L 1 bash -c 'get $0 $1'
  echo "$(date '+%F %T') OKX_TRADES_DONE" ;;
esac
