#!/bin/bash
# Re-download named Nasdaq ITCH files from scratch (same method as download_itch.sh).
#   setsid nohup scripts/download_itch_retry.sh S121225-v50.txt.gz S121125-v50.txt.gz >> logs/itch_download.log 2>&1 &
cd "$(dirname "$0")/../data/itch/raw" || exit 1
BASE="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
for f in "$@"; do
  want=$(curl -sI --max-time 30 "$BASE/$f" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
  ok=0
  for try in $(seq 1 3000); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "$(date '+%F %T') OK $f $have (connections: $try, re-downloaded)"; ok=1; break; fi
    curl -s -C - --connect-timeout 30 --speed-limit 1500000 --speed-time 10 "$BASE/$f" -o "$f"
    sleep 2
  done
  [ $ok = 1 ] || echo "$(date '+%F %T') FAILED $f"
done
