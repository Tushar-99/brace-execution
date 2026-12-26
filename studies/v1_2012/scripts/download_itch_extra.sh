#!/bin/bash
# One more Nasdaq ITCH sample day (30 May 2019), which Nasdaq keeps in its PSX folder. Same method as download_itch.sh.
cd "$(dirname "$0")/../data/itch/raw" || exit 1
U="https://emi.nasdaq.com/ITCH/Nasdaq%20PSX%20ITCH/05302019.NASDAQ_ITCH50.gz"; f=05302019.NASDAQ_ITCH50.gz
want=$(curl -sI --max-time 30 "$U" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
for try in $(seq 1 3000); do
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "$(date '+%F %T') OK $f $have (connections: $try)"; exit 0; fi
  curl -s -C - --connect-timeout 30 --speed-limit 1500000 --speed-time 10 "$U" -o "$f"
  sleep 2
done
echo "$(date '+%F %T') FAILED $f"
