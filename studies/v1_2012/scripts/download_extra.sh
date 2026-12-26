#!/bin/bash
# More free order-book data found on 2026-11-14 (no login), resumable; complete files are skipped.
#   chix          : Nasdaq Canada (CHI-X Canada, CXC) CHIXMMD order-by-order feed, 22 days 2020-08-31 .. 2020-09-30,
#                   from Nasdaq's public sample server                         -> data/raw/chix/
#   binance_depth : Binance USD-M futures "bookDepth" (depth within +-1..5 % of mid, ~30 s snapshots), BTC/ETH/SOL,
#                   daily since 2023-01-01, each zip checked against its published SHA-256 -> data/raw/binance/bookDepth/<SYM>/
#   hf            : open Hugging Face datasets with a stated licence (one folder each) -> data/raw/hf/<owner>__<name>/
#   setsid nohup scripts/download_extra.sh chix >> logs/extra_download.log 2>&1 < /dev/null &
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
get() {   # get URL DEST [racing]: resumable, size checked against Content-Length; "racing" drops slow connections
  u=$1; d=$2
  want=$(curl -sI -L --max-time 60 "$u" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  for try in $(seq 1 400); do
    have=$(stat -c %s "$d" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "$(date '+%F %T') OK $(basename "$d") $have"; return 0; fi
    if [ "$3" = racing ]; then curl -s -C - --connect-timeout 30 --speed-limit 1500000 --speed-time 10 "$u" -o "$d"
    else curl -s -L -C - --connect-timeout 30 --max-time 3600 "$u" -o "$d"; fi
    sleep 2
  done
  echo "$(date '+%F %T') FAILED $u have=$(stat -c %s "$d" 2>/dev/null) want=$want"; return 1
}
export -f get
case $1 in
chix)
  dir=$ROOT/data/raw/chix; mkdir -p "$dir"
  base="https://emi.nasdaq.com/Nasdaq%20Canada/CHIX"
  for i in 1 2 3 4 5; do h=$(curl -s --max-time 120 "$base/"); [ -n "$h" ] && break; sleep 5; done
  echo "$h" | grep -i -o 'href="[^"]*"' | sed 's/^[hH][rR][eE][fF]="//; s/"$//; s#.*/##' | grep -E '\.(gz|pcap)$' | sort -u > "$dir/_list.txt"
  echo "$(date '+%F %T') chix start: $(wc -l < "$dir/_list.txt") files"
  sed "s#^#$base/#" "$dir/_list.txt" | while read u; do echo "$u $dir/$(basename "$u")"; done | xargs -P 2 -L 1 bash -c 'get $0 $1 racing'
  # spec: https://www.nasdaq.com/docs/2025/07/11/Nasdaq-Canada-Multicast-Market-Data-Specification-CHIXMMD-1.1-V3.5.pdf
  n=$(for f in $(cat "$dir/_list.txt"); do [ -s "$dir/$f" ] && echo; done | wc -l)
  echo "$(date '+%F %T') CHIX_DONE $n of $(wc -l < "$dir/_list.txt") files" ;;
binance_depth)
  B="https://data.binance.vision/data/futures/um/daily/bookDepth"
  for s in BTCUSDT ETHUSDT SOLUSDT; do
    dir=$ROOT/data/raw/binance/bookDepth/$s; mkdir -p "$dir"; touch "$dir/_verified.txt"
    d=2023-01-01; last=$(date -u -d "yesterday" +%F)   # a day not yet published has no checksum and is skipped (NOSUM)
    while [ ! "$d" \> "$last" ]; do echo "$s $d"; d=$(date -u -d "$d + 1 day" +%F); done | while read s d; do
      f=$s-bookDepth-$d.zip; grep -qxF "$f" "$dir/_verified.txt" && continue; echo "$B/$s/$f $dir/$f"
    done | xargs -P 2 -L 1 bash -c '
      u=$0; d=$1; f=$(basename "$d")
      sum=$(curl -s --max-time 60 "$u.CHECKSUM" | awk "{print \$1}")
      case $sum in [0-9a-f]*) ;; *) echo "$(date "+%F %T") NOSUM $f"; exit 0 ;; esac
      for t in 1 2 3; do
        curl -s -L --max-time 600 -o "$d" "$u"
        if [ "$(sha256sum "$d" | cut -d" " -f1)" = "$sum" ]; then echo "$f" >> "$(dirname "$d")/_verified.txt"; exit 0; fi
        sleep 3
      done
      rm -f "$d"; echo "$(date "+%F %T") FAILED $u"'
    echo "$(date '+%F %T') BINANCE_DEPTH_DONE $s $(sort -u "$dir/_verified.txt" | wc -l) files"
  done ;;
hf)
  # Ungated datasets with a licence that allows research use; gated or unlicensed ones are listed in the data survey
  # (lob_bench last: 52k small files, ~3 files/s on GlusterFS)
  for id in LeonardoBerti/TRADES-LOB AdamAtractor/Crypto-L2-Orderbook-Depth-24-Instruments AdamAtractor/24_crypto_orderbook_30lvl \
            predict-quant/binance-future-orderbook Goooddy/crypto-lob-stream mythezone/LOBench-A-share-processed \
            peernagy/lob_bench; do
    dir=$ROOT/data/raw/hf/${id/\//__}; mkdir -p "$dir"
    [ -f "$dir/_complete" ] && continue
    echo "$(date '+%F %T') hf $id start"
    if HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_ENABLE_HF_TRANSFER=0 "$ROOT/.venv/bin/python" -I -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], max_workers=2)
' "$id" "$dir"; then touch "$dir/_complete"; echo "$(date '+%F %T') HF_OK $id $(du -sh "$dir" | cut -f1)"
    else echo "$(date '+%F %T') HF_FAILED $id"; fi
  done
  echo "$(date '+%F %T') HF_DONE" ;;
esac
