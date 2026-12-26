#!/bin/bash
# More OKX order books (no login), found through OKX's market-data-history API on 2026-11-14; newest days first;
# resumable; 404 days recorded in _missing.txt. Paths: .../orderbook/L2/<lv>/daily/ until 2026-08-04, .../orderbook/pro/L2/
# from 2026-08-05.
#   spot5000 : spot, 5000 levels, since ~2025-11 (deep enough for depth bands that the 400-level files censor)
#   swap5000 : USDT perpetual swaps, 5000 levels, since ~2025-11
#   swap400  : USDT perpetual swaps, 400 levels, since 2023-01-01 (a second full-depth perpetual venue next to Bybit)
#   -> data/raw/okx_spot5000/<INST>/, data/raw/okx_swap5000/<INST>-SWAP/, data/raw/okx_swap/<INST>-SWAP/
#   setsid nohup scripts/download_okx_more.sh spot5000 swap5000 swap400 >> logs/okx_more_download.log 2>&1 < /dev/null &
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
get() {
  u=$1; d=$2; mkdir -p "$(dirname "$d")"
  grep -qxF "$u" "$(dirname "$d")/_missing.txt" 2>/dev/null && return 0
  h=$(curl -sI --max-time 60 "$u" | tr -d '\r'); code=$(echo "$h" | awk 'NR==1{print $2}')
  if [ "$code" = 404 ]; then echo "$u" >> "$(dirname "$d")/_missing.txt"; return 0; fi
  [ "$code" = 200 ] || { echo "$(date '+%F %T') HEAD $code $u"; return 1; }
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
url() {  # url LEVELS INSTID DATE
  D=${3//-/}; [ "$3" \> "2026-08-04" ] && p=pro/L2 || p=L2
  echo "https://static.okx.com/cdn/okx/match/orderbook/$p/$1/daily/$D/$2-L2orderbook-$1-$3.tar.gz"
}
for mode in "$@"; do
  case $mode in spot5000) lv=5000lv; sfx=""; dir=okx_spot5000; first=2025-10-01 ;;
                swap5000) lv=5000lv; sfx="-SWAP"; dir=okx_swap5000; first=2025-10-01 ;;
                swap400)  lv=400lv;  sfx="-SWAP"; dir=okx_swap; first=2023-01-01 ;; *) continue ;; esac
  echo "$(date '+%F %T') okx $mode start"
  d=$(date -u -d "1 day ago" +%F)
  while [ ! "$d" \< "$first" ]; do
    for s in BTC-USDT ETH-USDT SOL-USDT; do i=$s$sfx; echo "$(url $lv $i $d) $ROOT/data/raw/$dir/$i/$i-L2orderbook-$lv-$d.tar.gz"; done
    d=$(date -u -d "$d - 1 day" +%F)
  done | xargs -P 2 -L 1 bash -c 'get $0 $1'
  echo "$(date '+%F %T') OKX_${mode}_DONE"
done
