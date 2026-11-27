#!/bin/bash
# Amendment A10: submit the DGX jobs as soon as a QoS has room (each QoS takes one submitted job per user; the user's
# other jobs are never touched), and pull the A10 outputs back every 5 minutes (only A10 files: stack@qrr policies and
# episodes, a10 run records, results/a10_fills, a10 logs). Writes logs/A10_T10_DONE on the cluster once the five
# stack@qrr policies are here (gate of the cluster replay lists ev10r, fr10q). Stops when every DGX A10 list is done,
# no A10 job is left on the DGX, and one last sync has run. Light (ssh + rsync); runs on n65:
#   setsid nohup bash scripts/a10_dgx_watch.sh >> logs/a10_watch.log 2>&1 < /dev/null &
F=/wd/users/s24124/BRACE_v2/full_implementation
D=s24124@dgx-login.iitmandi.ac.in
R=brace_dgx/v2/run
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
declare -A RES=([qos_full]="-p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:1 -c 24 --mem=180G"
                [qos_medium]="-p medium-b200 --qos=qos_medium --gres=gpu:nvidia_b200_3g.90gb:1 -c 12 --mem=90G"
                [qos_small]="-p small-b200 --qos=qos_small --gres=gpu:nvidia_b200_1g.45gb:1 -c 6 --mem=45G")
declare -A PER=([qos_full]="PA=5,PB=5,PH=8" [qos_medium]="PA=3,PB=2,PH=4" [qos_small]="PA=2,PB=1,PH=2")
say() { echo "$(date '+%F %T') $*"; }

left() {   # number of DGX A10 jobs (t10 ev10 fd10 fd10q) not done yet
  timeout 120 $S $D 'cd ~/brace_dgx/v2/run && python3 ../code/scripts/a10_left.py'
}

sync() {
  rsync -a -e "$S" --include='stack@qrr_s*.pt' --exclude='*' "$D:$R/checkpoints/policies/" "$F/checkpoints/policies/" 2>&1 | tail -n 1
  rsync -a -e "$S" --include='train/' --include='calls/' --include='failed/' --include='train/stack@qrr_s*' \
    --include='calls/eval_*_a10_*' --include='calls/eval_e8_grid_stack@qrr*' --include='calls/a10*' --include='failed/eval_*_a10_*' \
    --include='failed/eval_e8_grid_stack@qrr*' --include='failed/a10*' --exclude='*' "$D:$R/results/runs/" "$F/logs/dgx/a10_runs/" 2>&1 | tail -n 1
  rsync -a -m -e "$S" --exclude='*.tmp' --include='*/' --include='stack@qrr_s*.parquet' --exclude='*' "$D:$R/results/episodes/" "$F/results/episodes/" 2>&1 | tail -n 1
  rsync -a -e "$S" --exclude='.*.tmp' "$D:$R/results/a10_fills/" "$F/results/a10_fills/" 2>&1 | tail -n 1
  mkdir -p "$F/logs/dgx"
  rsync -a -e "$S" --include='dgx_a10*' --include='A10_*' --exclude='*' "$D:$R/logs/" "$F/logs/dgx/" 2>&1 | tail -n 1
  local n=0; for s in 0 1 2 3 4; do [ -f "$F/checkpoints/policies/stack@qrr_s$s.pt" ] && n=$((n + 1)); done
  [ $n = 5 ] && [ ! -f "$F/logs/A10_T10_DONE" ] && { touch "$F/logs/A10_T10_DONE"; say "five stack@qrr policies on the cluster: A10_T10_DONE"; }
  say "synced: stack@qrr policies $n, stack@qrr episode files $(find $F/results/episodes -name 'stack@qrr_s*.parquet' | wc -l), fill files $(find $F/results/a10_fills -name '*.parquet' 2>/dev/null | wc -l)"
}

mkdir -p "$F/results/a10_fills" "$F/logs/dgx/a10_runs"
roles_sent=0; last_sync=0
while :; do
  n_left=$(left); [ -z "$n_left" ] && { say "DGX not reachable"; sleep 120; continue; }
  q=$(timeout 60 $S $D 'squeue -u s24124 -h -o "%i|%j|%q|%T"')
  mine=$(echo "$q" | grep -c '|brace-a10|')
  if [ "$n_left" -gt 0 ]; then
    for qos in qos_medium qos_small qos_full; do
      echo "$q" | grep -q "|$qos|" && continue                 # that QoS is in use (by any job of this user)
      [ $roles_sent -ge 3 ] && continue
      role=help; [ $roles_sent = 0 ] && role=main
      # a later helper only while enough work is left for it to matter
      [ $role = help ] && [ "$n_left" -lt 6 ] && continue
      out=$(timeout 60 $S $D "cd ~/brace_dgx/v2/code && sbatch -J brace-a10 ${RES[$qos]} -t 12:00:00 -o \$HOME/brace_dgx/v2/logs_slurm/%x_%j.out --export=ALL,ROLE=$role,${PER[$qos]} scripts/a10_dgx_job.sh" 2>&1)
      say "submit $role on $qos: $out"
      echo "$out" | grep -q "Submitted batch job" && { roles_sent=$((roles_sent + 1)); q="$q
x|brace-a10|$qos|PENDING"; }
    done
  fi
  now=$(date +%s)
  if [ $((now - last_sync)) -ge 300 ]; then sync; last_sync=$now; fi
  if [ "$n_left" = 0 ] && [ "$mine" = 0 ] && [ $roles_sent -gt 0 ]; then sync; say "all DGX A10 lists done, final sync complete"; break; fi
  sleep 120
done
