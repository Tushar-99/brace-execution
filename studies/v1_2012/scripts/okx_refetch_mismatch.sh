#!/bin/bash
# One-off (2026-11-27): OKX now serves 17 swap 400-level archives (Jul-Aug 2024) with a different size than our
# copies, so download_okx_more.sh keeps trying to resume them and logs FAILED. Our copies pass `tar -tzf`, but a
# resume would append another version's tail. This fetches each file again in FULL (no resume) to <file>.fresh;
# scripts/okx_refetch_swap.sbatch then tests each .fresh archive and replaces the old copy only if it is intact.
#   setsid nohup scripts/okx_refetch_mismatch.sh >> logs/okx_verify/refetch.log 2>&1 < /dev/null &
B=/wd/users/s24124/BRACE; cd $B || exit 1
fetch() {
  f=$1; inst=${f%%-L2orderbook*}; d=${f##*-400lv-}; d=${d%.tar.gz}; D=${d//-/}
  u=https://static.okx.com/cdn/okx/match/orderbook/L2/400lv/daily/$D/$f; p=$B/data/raw/okx_swap/$inst/$f
  want=$(curl -sI --max-time 60 "$u" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  for try in 1 2 3; do
    rm -f "$p.fresh"; curl -s --connect-timeout 30 --max-time 3600 -o "$p.fresh" "$u"
    have=$(stat -c %s "$p.fresh" 2>/dev/null || echo 0)
    [ -n "$want" ] && [ "$have" = "$want" ] && { echo "$(date '+%F %T') FRESH $f $have"; return 0; }
  done
  rm -f "$p.fresh"; echo "$(date '+%F %T') FRESH_FAILED $f want=$want"; return 1
}
export -f fetch; export B
xargs -P 2 -n 1 bash -c 'fetch $0' < $B/logs/okx_verify/files.txt
echo "$(date '+%F %T') REFETCH_DONE"
