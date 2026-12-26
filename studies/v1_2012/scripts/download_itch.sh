#!/bin/bash
# Download Nasdaq's public TotalView-ITCH 5.0 sample days (https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/) to data/itch/raw.
# Resumable; newest days first; 3 files at a time. Size is checked against the server's Content-Length.
# The server's connections are either fast (about 15 MB/s) or very slow (about 40 KB/s), seemingly at random, so a
# connection that stays under 1.5 MB/s for 10 s is dropped and the download resumes on a new one.
#   setsid nohup scripts/download_itch.sh >> logs/itch_download.log 2>&1 &
cd "$(dirname "$0")/../data/itch/raw" || exit 1
BASE="https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH"
FILES="S121225-v50.txt.gz S121125-v50.txt.gz S121025-v50.txt.gz S120925-v50.txt.gz S120825-v50.txt.gz
S061226-v50.txt.gz S112825-v50.txt.gz itch50_05_18.gz itch50_05_15.gz
S081321-v50.txt.gz S071321-v50.txt.gz 01302020.NASDAQ_ITCH50.gz 12302019.NASDAQ_ITCH50.gz 10302019.NASDAQ_ITCH50.gz
S101819-v50.txt.gz 08302019.NASDAQ_ITCH50.gz 07302019.NASDAQ_ITCH50.gz 03272019.NASDAQ_ITCH50.gz 01302019.NASDAQ_ITCH50.gz"
fetch_one() {
  f=$1
  want=$(curl -sI --max-time 30 "$BASE/$f" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
  for try in $(seq 1 3000); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "$(date '+%F %T') OK $f $have (connections: $try)"; return 0; fi
    curl -s -C - --connect-timeout 30 --speed-limit 1500000 --speed-time 10 "$BASE/$f" -o "$f"
    sleep 2
  done
  echo "$(date '+%F %T') FAILED $f have=$(stat -c %s "$f" 2>/dev/null) want=$want"; return 1
}
export -f fetch_one; export BASE
echo "$(date '+%F %T') start"
echo $FILES | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'fetch_one {}'
echo "$(date '+%F %T') ITCH_DOWNLOAD_DONE"
