#!/bin/bash
# Keeps every BRACE download running until tools/download_check.py finds nothing left to fetch (up to CUTOFF), then
# starts the archive integrity test. Runs on n65 (the only node with a fast internet link; the supervisor on n36
# cannot reach n65). Four lanes, at most 2 streams each: IEX, OKX, Bybit + Binance, Tardis (more venues; it waits out the
# free daily limit itself, so the watchdog only restarts it if it stops). Every 15 minutes: run the
# checker; for each lane that is idle and still has days to fetch, start another pass (at most 12 passes per lane).
# Writes /wd/users/s24124/BRACE/DOWNLOAD_STATUS.txt every cycle. A series the checker marks blocked (the source refuses
# access: IEX since 2026-11-17) is not restarted; once everything else is complete the integrity test is started
# anyway and the watchdog keeps checking hourly, so the blocked series resumes by itself if access returns.
#   setsid nohup scripts/download_watchdog.sh 2026-11-16 >> logs/download_watchdog.log 2>&1 < /dev/null &
B=/wd/users/s24124/BRACE; cd $B || exit 1
CUTOFF=${1:-$(date -d yesterday +%F)}
# Keep one owner of the inventory and status files. The lock holder closes the
# descriptor in the child so detached fetchers cannot retain the lock.
if [[ ${BRACE_DOWNLOAD_WATCHDOG_CHILD:-} != 1 ]]; then
  exec flock -n -o "$B/logs/.download_watchdog.lock" env BRACE_DOWNLOAD_WATCHDOG_CHILD=1 /bin/bash "$B/scripts/download_watchdog.sh" "$CUTOFF"
fi
ST=$B/DOWNLOAD_STATUS.txt; J=$B/logs/download_check.json; MAXP=12
declare -A PASSES=([iex]=0 [okx]=0 [bybit]=0 [tardis]=0)
running() {
  case $1 in
    iex) pgrep -u "$USER" -f 'scripts/[i]ex_fetch.sh' >/dev/null ;;
    okx) pgrep -u "$USER" -f '[d]ownload_okx' >/dev/null ;;
    bybit) pgrep -u "$USER" -f '[d]ownload_crypto.sh bybit|[d]ownload_crypto2.sh bybitspot|[d]ownload_extra.sh binance' >/dev/null ;;
    tardis) pgrep -u "$USER" -f 'scripts/[d]ownload_tardis_more.sh' >/dev/null ;;
  esac
}
needs() {   # lane has days to fetch according to the last check
  python3 -I -c '
import json,sys
d=json.load(open(sys.argv[1]))["series"]; lane=sys.argv[2]
pre={"iex":("iex_",),"okx":("okx",),"bybit":("bybit","binance"),"tardis":("tardis_more",)}[lane]
print(sum((v.get("to_fetch") or 0) for k,v in d.items() if k.startswith(pre) and not v.get("blocked")))' "$J" "$1"
}
start() {
  PASSES[$1]=$(( PASSES[$1] + 1 )); echo "$(date '+%F %T') start $1 pass ${PASSES[$1]}"
  case $1 in
    iex)  # days the checker found published again (e.g. a day IEX had not posted yet) leave the no-file list
          python3 -I -c '
import json,sys
d=json.load(open(sys.argv[1]))["series"]["iex_deepplus"]; f=sys.argv[2]
todo=set(d.get("to_fetch_days",[]))
try: lines=open(f).read().split()
except FileNotFoundError: lines=[]
keep=[x for x in lines if x not in todo]
open(f,"w").write("".join(x+"\n" for x in sorted(set(keep))))' "$J" $B/data/iex/deepplus/_nofile.txt
          rm -f $B/data/iex/stage/_fetch_finished
          IEX_CHECK_MANIFEST="$J" setsid nohup scripts/iex_fetch.sh >> logs/iex_fetch.log 2>&1 < /dev/null & ;;
    okx)  setsid nohup bash -c 'scripts/download_okx2.sh book; scripts/download_okx2.sh trades; scripts/download_okx_more.sh spot5000 swap5000 swap400' >> logs/okx_retry.log 2>&1 < /dev/null & ;;
    tardis) setsid nohup scripts/download_tardis_more.sh >> logs/tardis_more.log 2>&1 < /dev/null & ;;
    bybit) setsid nohup bash -c 'scripts/download_crypto.sh bybit BTCUSDT ETHUSDT SOLUSDT; scripts/download_crypto2.sh bybitspot BTCUSDT ETHUSDT SOLUSDT; scripts/download_extra.sh binance_depth' >> logs/bybit_retry.log 2>&1 < /dev/null & ;;
  esac
}
rebuild_staged() {
  local receipt day iso
  for receipt in "$B"/data/iex/stage/*.verified.json; do
    [ -s "$receipt" ] || continue
    day=$(basename "$receipt" .verified.json)
    [[ "$day" =~ ^[0-9]{8}$ ]] || continue
    iso="${day:0:4}-${day:4:2}-${day:6:2}"
    [[ ! -e "$B/data/iex/lobster/_done_$iso" ]] || continue
    [[ -s "$B/data/iex/stage/$day.pcap.gz" || -s "$B/data/iex/deepplus/$day.bin.zst" ]] || continue
    scripts/sbatch_once.sh "iex-rebuild-$day" -p day,lowpr -c 6 -t 05:00:00 \
      -o "logs/iex_rebuild_${day}_%j.log" scripts/iex_rebuild_day.sh "$day" || return 1
  done
}
status() {
  {
    echo "BRACE downloads, checked $(date '+%F %T') on $(hostname), cutoff $CUTOFF"
    echo "Data root: $B/data"; echo
    cat $B/logs/download_check.txt; echo
    for l in iex okx bybit tardis; do running $l && s=running || s=idle; echo "lane $l: $s, passes started by the watchdog: ${PASSES[$l]}"; done
    echo; echo "IEX filtered days: $(ls $B/data/iex/deepplus/*.done 2>/dev/null | wc -l)   staged raw days: $(ls $B/data/iex/stage/*.pcap.gz 2>/dev/null | wc -l)   converted days: $(ls $B/data/iex/lobster/_done_* 2>/dev/null | wc -l)"
    echo "SLURM: $(squeue -h -u $USER -o '%j:%T' 2>/dev/null | tr '\n' ' ')"
    if [ -f $B/data/DOWNLOADS_COMPLETE ]; then echo; cat $B/data/DOWNLOADS_COMPLETE; fi
    if grep -q '"blocked": true' "$J"; then echo; echo "IEX access remains blocked for the outstanding sessions. See the per-date results in logs/download_check.json."; fi
    [ -f $B/logs/.integrity_submitted ] && echo "Integrity test: submitted (logs/data_integrity_p*.out, results logs/data_integrity/)"
  } > $ST.tmp; mv -f $ST.tmp $ST
}
integrity() {   # archive integrity test, once, in 3 parts on fast CPU nodes
  if [ ! -f $B/logs/.integrity_submitted ]; then
    XG=n36,n66,n69,n70,n71,n72,n74,n75,n76,n77,n78,n79,n83,n84,n91,n126,n155,n184
    for i in 0 1 2; do scripts/sbatch_once.sh data-integrity-$i -p lowpr,week -x $XG -c 3 -t 3-00:00:00 -o logs/data_integrity_p${i}_%j.out --export=ALL,INTEGRITY_PART=$i/3 scripts/data_integrity.sh || return 1; done
    touch $B/logs/.integrity_submitted; echo "$(date '+%F %T') integrity test submitted (3 parts)"
  fi
}
echo "$(date '+%F %T') watchdog start on $(hostname), cutoff $CUTOFF"
while :; do
  python3 -I tools/download_check.py --cutoff $CUTOFF --json $J > logs/download_check.txt 2>&1; rc=$?
  rebuild_staged || { echo "$(date '+%F %T') rebuild submission failed; retrying"; sleep 60; continue; }
  if [ $rc = 0 ] && ! running iex && ! running okx && ! running bybit && ! running tardis; then
    echo "All downloads complete up to $CUTOFF (checked $(date '+%F %T'))." > $B/data/DOWNLOADS_COMPLETE
    touch $B/data/iex/stage/_fetch_finished
    status; echo "$(date '+%F %T') ALL_DOWNLOADS_COMPLETE"
    integrity || { sleep 60; continue; }
    status; break
  fi
  nap=900
  if [ $rc = 2 ] && ! running okx && ! running bybit && ! running iex && ! running tardis; then
    PASSES[iex]=0    # provider access can recover after the historical retry budget was used
    [ -f $B/logs/.blocked_noted ] || { echo "$(date '+%F %T') COMPLETE_EXCEPT_BLOCKED: $(tail -n 1 logs/download_check.txt)"; touch $B/logs/.blocked_noted; }
    integrity; nap=3600
  fi
  for l in iex okx bybit tardis; do
    running $l && continue
    n=$(needs $l 2>/dev/null || echo 1)
    if [ "${n:-1}" -gt 0 ]; then
      if [ ${PASSES[$l]} -lt $MAXP ]; then start $l; else echo "$(date '+%F %T') lane $l still has $n days to fetch after $MAXP passes: needs a look"; fi
    fi
  done
  status
  sleep $nap
done
