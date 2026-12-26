#!/bin/bash
# IEX DEEP+ download half of the IEX pipeline (download only, no decompression): most cluster nodes have no internet
# or ~1 MB/s, n65 has ~14 MB/s per connection, so the raw daily captures are fetched on n65 into a small staging area
# (STAGE_MAX staging slots). The watchdog submits iex_rebuild_day.sh to validate each book and archive its raw capture.
#   setsid nohup scripts/iex_fetch.sh >> logs/iex_fetch.log 2>&1 < /dev/null &
ROOT=${BRACE_DOWNLOAD_ROOT:-/wd/users/s24124/BRACE}
OUT=$ROOT/data/iex/deepplus; ST=$ROOT/data/iex/stage; mkdir -p "$OUT" "$ST"
export ROOT OUT ST STAGE_MAX=${STAGE_MAX:-6}
# Check each session individually. Readability of the newest held day only helps interpret a 404.
CTRL=$(ls "$OUT" | grep -E '^[0-9]{8}\.done$' | sort | tail -n 1 | cut -c1-8); export CTRL
visible() { curl -s --max-time 60 "https://storage.googleapis.com/storage/v1/b/iex/o/data%2Ffeeds%2F$1%2F$1_IEXTP1_DPLS1.0.pcap.gz?fields=size" | grep -q '"size"'; }
export -f visible
fetch_day() {
  d=$1; obj="data%2Ffeeds%2F$d%2F${d}_IEXTP1_DPLS1.0.pcap.gz"; f=$ST/$d.pcap.gz
  { [ -f "$OUT/$d.done" ] && [ -s "$OUT/$d.bin.zst" ]; } && return 0
  [ -s "$f" ] && [ -s "$ST/$d.verified.json" ] && return 0
  grep -qxF "$d" "$OUT/_nofile.txt" 2>/dev/null && return 0
  meta=$(curl -s --max-time 60 "https://storage.googleapis.com/storage/v1/b/iex/o/$obj?fields=size")
  size=$(echo "$meta" | grep -o '"size": *"[0-9]*"' | grep -o '[0-9]*')
  if [ -z "$size" ]; then
    if echo "$meta" | grep -Eq '"code": *(401|403)'; then
      echo "$(date '+%F %T') REFUSED $d"; return 1
    fi
    if echo "$meta" | grep -q '"code": *404'; then
      if [ -n "$CTRL" ] && ! visible "$CTRL"; then echo "$(date '+%F %T') REFUSED $d (IEX also refuses $CTRL, a day already downloaded)"; return 1; fi
      echo "$d" >> "$OUT/_nofile.txt"; echo "$(date '+%F %T') NOFILE $d"; return 0
    fi
    echo "$(date '+%F %T') NOMETA $d"; return 1
  fi
  # Publish only checksum-verified captures. Daily locks also protect against a
  # concurrent manual recovery of the same object.
  while [ "$(find "$ST" -maxdepth 1 -type f \( -name '*.pcap.gz' -o -name '.*.partial' \) | wc -l)" -ge "$STAGE_MAX" ]; do
    # An existing capture or partial already occupies a slot.
    [[ -f "$f" ]] && break
    compgen -G "$ST/.$d.*.partial" >/dev/null && break
    sleep 30
  done
  python3 -I "$ROOT/tools/iex_capture.py" "$d" "$ST"

}
export -f fetch_day
days() {
  # The supervisor supplies the verified outstanding sessions at its fixed cutoff.
  if [ -n "${IEX_CHECK_MANIFEST:-}" ]; then
    python3 -I -c 'import json,sys
series = json.load(open(sys.argv[1]))["series"]["iex_deepplus"]
days = series.get("fetchable_days", series["to_fetch_days"])
for day in days:
    if len(day) != 8 or not day.isdigit(): raise ValueError("Invalid IEX date")
    print(day)' "$IEX_CHECK_MANIFEST"
    return
  fi
  for d in 20251128 20251208 20251209 20251210 20251211 20251212 20260515 20260518 20260612; do echo $d; done
  d=$(date -d "yesterday" +%Y%m%d)
  while [ "$d" -ge 20241209 ]; do [ "$(date -d "$d" +%u)" -le 5 ] && echo $d; d=$(date -d "$d - 1 day" +%Y%m%d); done
}
echo "$(date '+%F %T') iex-fetch start on $(hostname), $(days | awk '!s[$0]++' | wc -l) weekdays"
set -o pipefail
rc=0
for pass in 1 2; do
  if days | awk '!s[$0]++' | xargs -r -P 2 -I{} bash -c 'fetch_day "$1"' _ {}; then rc=0; break; else rc=1; fi
done
touch "$ST/_fetch_finished"
echo "$(date '+%F %T') IEX_FETCH_END status=$rc"
exit "$rc"
