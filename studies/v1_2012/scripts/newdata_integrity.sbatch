#!/bin/bash
#SBATCH -J newdata-integrity
#SBATCH -c 2
#SBATCH -t 06:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/okx_verify/newdata_integrity_%j.out
# 2026-11-27: (1) for each OKX swap archive re-fetched by scripts/okx_refetch_mismatch.sh: identical to ours -> drop it;
# different (OKX's CDN serves two versions of some files) and intact under tar -tzf -> replace the old copy (kept as <file>.old until this job ends OK); (2) archive test of every
# file downloaded since $SINCE (unzip -t for .zip, gzip -t for .gz), as scripts/data_integrity.sh does.
B=/wd/users/s24124/BRACE; R=$B/data/raw; SINCE=${SINCE:-"2026-11-27 12:50"}
echo "== OKX re-fetched archives"
while read f; do
  inst=${f%%-L2orderbook*}; p=$R/okx_swap/$inst/$f
  if [ ! -s "$p.fresh" ]; then echo "NOFRESH $f"; continue; fi
  if cmp -s "$p" "$p.fresh"; then rm -f "$p.fresh"; echo "IDENTICAL $f"
  elif tar -tzf "$p.fresh" >/dev/null 2>&1; then
    mv -f "$p" "$p.old" && mv -f "$p.fresh" "$p" && rm -f "$p.old" && echo "REPLACED $f (OKX's other version) $(stat -c %s "$p")"
  else echo "FRESH_BAD $f (old copy kept)"; rm -f "$p.fresh"; fi
done < $B/logs/okx_verify/files.txt
echo "== archives downloaded since $SINCE"
touch -d "$SINCE" /tmp/newdata_since_$$
n=0; bad=0
for f in $(find $R/okx $R/okx_trades $R/okx_spot5000 $R/okx_swap $R/okx_swap5000 $R/bybit $R/bybit_spot $R/binance -type f -newer /tmp/newdata_since_$$ \( -name '*.zip' -o -name '*.gz' \)); do
  case "$f" in *.zip) unzip -tq "$f" >/dev/null 2>&1 ;; *.gz) gzip -t "$f" 2>/dev/null ;; esac
  if [ $? = 0 ]; then n=$((n+1)); else bad=$((bad+1)); echo "BAD $f"; fi
done
rm -f /tmp/newdata_since_$$
echo "TESTED_OK $n BAD $bad"
echo NEWDATA_DONE
