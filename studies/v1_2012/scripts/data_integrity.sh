#!/bin/bash
# Integrity test of every downloaded archive: unzip -t (Bybit .zip, Binance .zip), gzip -t (.gz, OKX .tar.gz, ITCH,
# IEX, CHI-X). The downloaders only compared sizes with the server's Content-Length, so a truncated or corrupted
# transfer could pass. Results: logs/data_integrity/<source>.tsv  (status  size  path). Resumable: a file already
# tested OK at the same size is skipped.
#   sbatch -p week -x n66,n69,n70,n71,n72,n74,n75,n76,n77,n78,n79,n83,n84 -c 4 -t 1-00:00:00 -J data-integrity \
#          -o logs/data_integrity_%j.out scripts/data_integrity.sh
ROOT=/wd/users/s24124/BRACE; R=$ROOT/data/raw; L=$ROOT/logs/data_integrity; mkdir -p "$L"
export L
# INTEGRITY_PART=i/n: test every n-th file only (n jobs on different nodes share the work); results go to
# <source>.p<i>.tsv, and a file already tested OK in any results file is skipped.
PART=${INTEGRITY_PART:-0/1}; PI=${PART%/*}; PN=${PART#*/}; export PI
check() {   # check SOURCE PATH
  src=$1; f=$2; sz=$(stat -c %s "$f")
  cat "$L/$src".*tsv 2>/dev/null | grep -qF "OK	$sz	$f" && return 0
  case $f in
    *.zip) unzip -tq "$f" >/dev/null 2>&1 ;;
    *.gz)  gzip -t "$f" 2>/dev/null ;;
    *) return 0 ;;
  esac
  rc=$?; [ $rc = 0 ] && st=OK || st=BAD
  [ "$sz" -lt 1024 ] && st=TINY
  printf '%s\t%s\t%s\n' "$st" "$sz" "$f" >> "$L/$src.p$PI.tsv"
}
export -f check
echo "$(date '+%F %T') integrity start on $(hostname)"
{
  find "$R/bybit" "$R/bybit_spot" -type f \( -name '*.zip' -o -name '*.gz' \) | sed 's/^/bybit /'
  find "$R/okx" -type f -name '*.tar.gz' | sed 's/^/okx /'
  find "$R/binance" -type f -name '*.zip' 2>/dev/null | sed 's/^/binance /'
  find "$R/chix" "$R/iex" "$R/okx_trades" -type f \( -name "*.gz" -o -name "*.zip" \) 2>/dev/null | sed "s/^/chix_iex_okxtrades /"
  find "$R/okx_spot5000" "$R/okx_swap" "$R/okx_swap5000" -type f -name "*.tar.gz" 2>/dev/null | sed "s/^/okx_more /"
  find "$ROOT/data/itch/raw" "$ROOT/data/itch/raw_bx" "$ROOT/data/itch/raw_psx" -type f -name '*.gz' | sed 's/^/itch /'
} | awk -v i="$PI" -v n="$PN" 'NR % n == i' | xargs -P "${INTEGRITY_PAR:-2}" -L 1 bash -c 'check $0 $1'
for s in bybit okx okx_more binance chix_iex_okxtrades itch; do
  ls "$L/$s".*tsv >/dev/null 2>&1 || continue
  echo "$s: $(cat "$L/$s".*tsv | awk -F'\t' '{last[$3]=$1} END{for(k in last) c[last[k]]++; for(s in c) printf "%s=%d ", s, c[s]}')"
done
echo "$(date '+%F %T') INTEGRITY_DONE"
