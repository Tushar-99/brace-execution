#!/bin/bash
# Free crypto order-book data (no login), resumable; existing complete files are skipped.
#   tardis : Tardis.dev free first-day-of-month files, tick-level L2 updates + trades (Coinbase BTC-USD, ETH-USD,
#            SOL-USD, 2019-06 .. 2026-11)                           -> data/raw/tardis/
#   bybit  : Bybit's public archive, every day since 2023-01-18, L2 snapshot + deltas every 100 ms (500 levels until
#            Aug 2025, then 200) + trades, USDT perpetuals            -> data/raw/bybit/{orderbook,trades}/<SYM>/
#   setsid nohup scripts/download_crypto.sh tardis >> logs/crypto_download.log 2>&1 &
#   setsid nohup scripts/download_crypto.sh bybit SOLUSDT BTCUSDT >> logs/crypto_download.log 2>&1 &
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
errbody() {          # true if DEST is a small JSON error message from the server instead of the data file
  [ -f "$1" ] && [ "$(stat -c %s "$1")" -lt 8192 ] && [ "$(head -c 1 "$1")" = "{" ]
}
fetch() {            # fetch URL DEST : skip if the size already matches; 404s are recorded, not retried
  u=$1; d=$2
  # Tardis free tier: once its transfer limit is hit, stop until the time the server gave (STOPFLAG holds it)
  [ -n "$STOPFLAG" ] && [ -f "$STOPFLAG" ] && [ "$(date +%s)" -lt "$(cat "$STOPFLAG")" ] && return 1
  want=$(curl -sI --max-time 30 "$u" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
  have=$(stat -c %s "$d" 2>/dev/null || echo 0)
  [ -n "$want" ] && [ "$have" = "$want" ] && ! errbody "$d" && return 0
  for try in 1 2 3 4 5 6; do
    code=$(curl -fsS -C - --connect-timeout 30 --max-time 3600 -o "$d" -w "%{http_code}" "$u")
    if errbody "$d"; then  # never keep an error message under the data file's name
      msg=$(tr -d ' \n' < "$d" | head -c 300); rm -f "$d"
      case $msg in
        *'"code":140'*) echo "$(date '+%F %T') UNAVAILABLE $u"; return 0 ;;
        *retryAfterSeconds*) ra=$(echo "$msg" | grep -o '"retryAfterSeconds":[0-9]*' | cut -d: -f2)
                             [ -n "$STOPFLAG" ] && echo $(( $(date +%s) + ${ra:-86400} )) > "$STOPFLAG"
                             echo "$(date '+%F %T') LIMIT $u $msg"; return 1 ;;
      esac
      code=error
    fi
    case $code in
      200|206|416) have=$(stat -c %s "$d" 2>/dev/null || echo 0)
                   if [ -z "$want" ] || [ "$have" = "$want" ]; then return 0; fi ;;
      401|403) echo "$(date '+%F %T') REFUSED $code $u"; return 1 ;;
      404) echo "$(date '+%F %T') MISSING $code $u"; return 0 ;;
    esac
    sleep 5
  done
  echo "$(date '+%F %T') FAILED $u"; return 1
}
fetch_tardis() {     # fetch_tardis URL DEST : Tardis answers with a 302 to signed Wasabi storage, so follow it (-L).
  # Downloads go to DEST.part and are kept only if they pass gzip -t, so an error body never lands under the data name.
  # No retries on the same URL inside one run: every request is charged to the free transfer quota.
  u=$1; d=$2; tmp=$d.part
  lim=$(cat "$STOPFLAG" 2>/dev/null); [ "$(date +%s)" -lt "${lim:-0}" ] && return 1
  code=$(curl -s -L --connect-timeout 30 --max-time 5400 -D "$tmp.h" -o "$tmp" -w "%{http_code}" "$u")
  if [ "$code" = 200 ] && gzip -t "$tmp" 2>/dev/null; then mv -f "$tmp" "$d"; rm -f "$tmp.h"; return 0; fi
  msg=$(head -c 400 "$tmp" 2>/dev/null | tr -d ' \n')
  if [ "$code" = 429 ] || echo "$msg" | grep -q '"code":277'; then
    ra=$(tr -d '\r' < "$tmp.h" | awk 'tolower($1)=="retry-after:"{v=$2} END{print v}')
    [ -z "$ra" ] && ra=$(echo "$msg" | grep -o '"retryAfterSeconds":[0-9]*' | cut -d: -f2)
    echo $(( $(date +%s) + ${ra:-86400} )) > "$STOPFLAG"
    echo "$(date '+%F %T') LIMIT $u retry-after ${ra:-?}s"; rm -f "$tmp" "$tmp.h"; return 1
  fi
  if echo "$msg" | grep -q '"code":140'; then echo "$(date '+%F %T') UNAVAILABLE $u"; rm -f "$tmp" "$tmp.h"; return 0; fi
  echo "$(date '+%F %T') FAILED $code $(stat -c %s "$tmp" 2>/dev/null)B $u $(echo "$msg" | head -c 160)"
  rm -f "$tmp" "$tmp.h"; return 1
}
export -f fetch fetch_tardis errbody
MODE=$1; shift
if [ "$MODE" = tardis ]; then
  # Files that pass gzip -t are listed in _verified.txt and never requested again (saves the free transfer quota).
  # The free tier has a transfer limit; when it is hit, _limit_until holds the reset time and the run stops; the
  # supervisor hook (scripts/keepalive_hook.sh) starts the next run after that time, until _complete exists.
  out=$ROOT/data/raw/tardis; mkdir -p "$out"; touch "$out/_verified.txt"
  export STOPFLAG=$out/_limit_until
  echo "$(date '+%F %T') tardis start"
  tlist() {
    for y in 2019 2020 2021 2022 2023 2024 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
      [ "$y$m" -lt 201906 ] && continue; [ "$y$m" -gt 202611 ] && continue
      for s in BTC-USD ETH-USD SOL-USD; do
        [ $s = SOL-USD ] && [ "$y$m" -lt 202107 ] && continue   # SOL-USD trades on Coinbase since 2021-06-17
        for t in incremental_book_L2 trades; do echo "$t $y $m $s coinbase_${t}_$y-$m-01_$s.csv.gz"; done
      done
    done; done
  }
  tlist | while read t y m s f; do
    grep -qxF "$f" "$out/_verified.txt" && continue
    echo "https://datasets.tardis.dev/v1/coinbase/$t/$y/$m/01/$s.csv.gz $out/$f"
  done | xargs -P 2 -L 1 bash -c 'fetch_tardis $0 $1 && [ -s "$1" ] && gzip -t "$1" 2>/dev/null && basename "$1" >> "$(dirname "$1")/_verified.txt"'
  want=$(tlist | wc -l); have=$(sort -u "$out/_verified.txt" | wc -l)
  if [ "$have" -ge "$want" ]; then touch "$out/_complete"; echo "$(date '+%F %T') TARDIS_DONE $have of $want files"
  else echo "$(date '+%F %T') TARDIS_PAUSED $have of $want files; next try after $(date -d @$(cat $STOPFLAG 2>/dev/null || date +%s) '+%F %T')"; fi
elif [ "$MODE" = bybit ]; then
  for s in "$@"; do
    ob=$ROOT/data/raw/bybit/orderbook/$s; tr=$ROOT/data/raw/bybit/trades/$s; mkdir -p "$ob" "$tr"
    echo "$(date '+%F %T') bybit $s start"
    curl -s --max-time 60 "https://quote-saver.bycsi.com/orderbook/linear/$s/" | grep -o "20[0-9-]*_${s}_ob[0-9]*\.data\.zip" | sort -u > "$ob/_list.txt"
    {
      sort -r "$ob/_list.txt" | while read f; do
        echo "https://quote-saver.bycsi.com/orderbook/linear/$s/$f $ob/$f"
        day=${f%%_*}
        echo "https://public.bybit.com/trading/$s/$s$day.csv.gz $tr/$s$day.csv.gz"
      done
    } | xargs -P 4 -L 1 bash -c 'fetch $0 $1'
    echo "$(date '+%F %T') BYBIT_DONE $s $(ls $ob/*.zip | wc -l) of $(wc -l < $ob/_list.txt) book files"
  done
fi
