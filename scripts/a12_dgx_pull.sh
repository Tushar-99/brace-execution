#!/bin/bash
# A12 (2026-11-23): copy the DGX copy of one root back to the cluster every 5 minutes while its DGX jobs run; final copy
# once no brace-a12 job of this user is left on the DGX. Pull only (no job submission, unlike a12_watch_v2.sh).
#   ROOT=main setsid nohup bash scripts/a12_dgx_pull.sh >> /wd/users/s24124/BRACE_A12/logs/a12_dgx_pull.log 2>&1 < /dev/null &
A=/wd/users/s24124/BRACE_A12
D=s24124@dgx-login.iitmandi.ac.in
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
ROOT=${ROOT:-main}
say() { echo "$(date '+%F %T') $*"; }
pull() {
  timeout 900 rsync -a --no-links -e "$S" --exclude '*.tmp' --exclude '*.tmp.parquet' --exclude '.*.tmp' --exclude '.*.npz' \
    --exclude 'logs/claims/' --exclude 'logs/jobs/' --exclude '.mplcache/' --exclude 'READY' --exclude 'configs/' \
    "$D:brace_dgx/a12/roots/$ROOT/" "$A/$ROOT/" 2>&1 | grep -v "skipping non-regular" | tail -n 2
}
while :; do
  n=$(timeout 60 $S $D 'squeue -u s24124 -h -n brace-a12 | wc -l' 2>/dev/null)
  if [ -z "$n" ]; then say "DGX not reachable"; sleep 120; continue; fi
  pull
  say "$ROOT pulled; brace-a12 jobs on the DGX: $n"
  if [ "$n" = 0 ]; then pull; say "no DGX job left: final pull done"; break; fi
  sleep 300
done
