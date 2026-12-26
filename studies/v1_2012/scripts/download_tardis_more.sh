#!/bin/bash
# Tardis.dev free first-day-of-month datasets (no API key) for more venues, BTC / ETH / SOL, every month available:
#   deribit          BTC-PERPETUAL, ETH-PERPETUAL (2019-04 on), SOL_USDC-PERPETUAL (2022-04 on)
#   binance-futures  BTCUSDT, ETHUSDT (2019-12 on), SOLUSDT (2020-10 on)          (USD-M perpetuals)
#   binance          BTCUSDT, ETHUSDT (2019-04 on), SOLUSDT (2020-09 on)          (spot)
#   okex-swap        BTC/ETH-USDT-SWAP (2020-01 on), SOL-USDT-SWAP (2021-02 on), up to 2022-12 only: OKX's own
#                    archive (data/raw/okx_swap) already holds every day from 2023-01-01.
# Data types: incremental_book_L2 (full depth) and trades; perpetuals also derivative_ticker (funding, mark price,
# open interest) and liquidations. Left out: quotes, book_snapshot_5/25 and book_ticker, which are views of the same
# feeds. Newest month first, all venues together, so a partial download is a complete recent block.
# The free tier allows roughly 35 GB a day (measured on the Coinbase run). When Tardis reports the limit, this script
# sleeps until the reset time Tardis gives and continues, until every file is verified (gzip -t) or Tardis says it
# does not exist. Two streams, run on n65 only (the only fast internet link).
#   setsid nohup scripts/download_tardis_more.sh >> logs/tardis_more.log 2>&1 < /dev/null &
ROOT=/wd/users/s24124/BRACE; OUT=$ROOT/data/raw/tardis_more; mkdir -p "$OUT"
export OUT STOPFLAG=$OUT/_limit_until
touch "$OUT/_verified.txt" "$OUT/_unavailable.txt"
fetch_tardis() {     # fetch_tardis URL DEST : Tardis answers with a 302 to signed Wasabi storage, so follow it (-L).
  # Downloads go to DEST.part and are kept only if they pass gzip -t, so an error body never lands under the data name.
  # No retries on the same URL inside one round: every request is charged to the free transfer quota.
  u=$1; d=$2; tmp=$d.part
  lim=$(cat "$STOPFLAG" 2>/dev/null); [ "$(date +%s)" -lt "${lim:-0}" ] && return 1
  mkdir -p "$(dirname "$d")"
  code=$(curl -s -L --connect-timeout 30 --max-time 7200 -D "$tmp.h" -o "$tmp" -w "%{http_code}" "$u")
  if [ "$code" = 200 ] && gzip -t "$tmp" 2>/dev/null; then
    mv -f "$tmp" "$d"; rm -f "$tmp.h"; basename "$d" >> "$OUT/_verified.txt"
    echo "$(date '+%F %T') OK $(stat -c %s "$d") $(basename "$d")"; return 0
  fi
  msg=$(head -c 400 "$tmp" 2>/dev/null | tr -d ' \n')
  if [ "$code" = 429 ] || echo "$msg" | grep -q '"code":277'; then
    ra=$(tr -d '\r' < "$tmp.h" | awk 'tolower($1)=="retry-after:"{v=$2} END{print v}')
    [ -z "$ra" ] && ra=$(echo "$msg" | grep -o '"retryAfterSeconds":[0-9]*' | cut -d: -f2)
    echo $(( $(date +%s) + ${ra:-86400} )) > "$STOPFLAG"
    echo "$(date '+%F %T') LIMIT $u retry-after ${ra:-?}s"; rm -f "$tmp" "$tmp.h"; return 1
  fi
  if echo "$msg" | grep -q '"code":140'; then
    basename "$d" >> "$OUT/_unavailable.txt"; echo "$(date '+%F %T') UNAVAILABLE $u"; rm -f "$tmp" "$tmp.h"; return 0
  fi
  echo "$(date '+%F %T') FAILED $code $(stat -c %s "$tmp" 2>/dev/null)B $u $(echo "$msg" | head -c 160)"
  rm -f "$tmp" "$tmp.h"; return 1
}
export -f fetch_tardis
tlist() {   # exchange type year month symbol, newest month first
  ym=202611
  while [ $ym -ge 201904 ]; do
    for spec in "deribit BTC-PERPETUAL 201904 P" "deribit ETH-PERPETUAL 201904 P" "deribit SOL_USDC-PERPETUAL 202204 P" \
                "binance-futures BTCUSDT 201912 P" "binance-futures ETHUSDT 201912 P" "binance-futures SOLUSDT 202010 P" \
                "binance BTCUSDT 201904 S" "binance ETHUSDT 201904 S" "binance SOLUSDT 202009 S" \
                "okex-swap BTC-USDT-SWAP 202001 P" "okex-swap ETH-USDT-SWAP 202001 P" "okex-swap SOL-USDT-SWAP 202102 P"; do
      set -- $spec
      [ $ym -lt $3 ] && continue
      [ $1 = okex-swap ] && [ $ym -ge 202301 ] && continue
      types="incremental_book_L2 trades"; [ $4 = P ] && types="$types derivative_ticker liquidations"
      for t in $types; do echo "$1 $t ${ym:0:4} ${ym:4:2} $2"; done
    done
    m=${ym:4:2}; y=${ym:0:4}
    if [ "$m" = 01 ]; then ym=$(( y - 1 ))12; else ym=$y$(printf %02d $(( 10#$m - 1 ))); fi
  done
}
tlist | awk '{print $1"_"$2"_"$3"-"$4"-01_"$5".csv.gz"}' > "$OUT/_expected.txt"
want=$(wc -l < "$OUT/_expected.txt")
[ -f "$OUT/SOURCE.txt" ] || printf '%s\n' "Tardis.dev free first-day-of-month CSV datasets (no API key), retrieved from 2026-11-18." \
  "URL pattern: https://datasets.tardis.dev/v1/<exchange>/<type>/<YYYY>/<MM>/01/<symbol>.csv.gz" \
  "File names: <exchange>/<exchange>_<type>_<YYYY-MM-01>_<symbol>.csv.gz; scope in scripts/download_tardis_more.sh" > "$OUT/SOURCE.txt"
echo "$(date '+%F %T') tardis-more start on $(hostname): $want files expected"
for round in $(seq 1 400); do
  lim=$(cat "$STOPFLAG" 2>/dev/null); now=$(date +%s)
  if [ "${lim:-0}" -gt "$now" ]; then
    echo "$(date '+%F %T') PAUSED (free daily limit) $(sort -u "$OUT/_verified.txt" | wc -l) of $want files; resuming $(date -d @$(( lim + 60 )) '+%F %T')"
    sleep $(( lim - now + 60 ))
  fi
  tlist | while read e t y m s; do
    f=${e}_${t}_$y-$m-01_$s.csv.gz
    grep -qxF "$f" "$OUT/_verified.txt" && continue
    grep -qxF "$f" "$OUT/_unavailable.txt" && continue
    echo "https://datasets.tardis.dev/v1/$e/$t/$y/$m/01/$s.csv.gz $OUT/$e/$f"
  done > "$OUT/.todo"
  n=$(wc -l < "$OUT/.todo"); [ "$n" = 0 ] && break
  before=$(sort -u "$OUT/_verified.txt" | wc -l)
  xargs -P 2 -L 1 bash -c 'fetch_tardis $0 $1' < "$OUT/.todo"
  after=$(sort -u "$OUT/_verified.txt" | wc -l)
  lim=$(cat "$STOPFLAG" 2>/dev/null)
  # a round that ended without progress and without the limit (network trouble): wait before trying again
  [ "$after" = "$before" ] && [ "${lim:-0}" -le "$(date +%s)" ] && { echo "$(date '+%F %T') no progress this round; retry in 30 min"; sleep 1800; }
done
have=$(sort -u "$OUT/_verified.txt" | wc -l); un=$(sort -u "$OUT/_unavailable.txt" | wc -l)
if [ $(( have + un )) -ge "$want" ]; then touch "$OUT/_complete"; echo "$(date '+%F %T') TARDIS_MORE_DONE $have files verified, $un not published"
else echo "$(date '+%F %T') TARDIS_MORE_STOPPED $have verified, $un not published, of $want"; fi
