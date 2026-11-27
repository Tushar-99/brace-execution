#!/bin/bash
# Bring DGX results back to the cluster folder every 10 minutes (n65; rsync over ssh, light). Stops after the DGX
# writes V2_DGX_DONE and one last sync.   setsid nohup bash scripts/v2_dgx_sync.sh >> logs/dgx_sync.log 2>&1 &
F=/wd/users/s24124/BRACE_v2/full_implementation
D=s24124@dgx-login.iitmandi.ac.in
R=brace_dgx/v2/run
while :; do
  for d in checkpoints/policies results/runs results/episodes; do
    mkdir -p "$F/$d"
    rsync -a -e "ssh -o BatchMode=yes" "$D:$R/$d/" "$F/$d/" 2>&1 | tail -n 2
  done
  rsync -a -e "ssh -o BatchMode=yes" --include='dgx_*' --include='V2_DGX_*' --exclude='*' "$D:$R/logs/" "$F/logs/dgx/" 2>&1 | tail -n 2
  echo "$(date '+%F %T') synced: $(ls $F/checkpoints/policies 2>/dev/null | wc -l) policies, $(find $F/results/episodes -name '*.parquet' 2>/dev/null | wc -l) episode files"
  [ -f "$F/logs/dgx/V2_DGX_DONE" ] && { echo "DGX done, final sync complete"; break; }
  sleep 600
done
