#!/bin/bash
# Amendment A12 watcher (n65, light: ssh + rsync, no compute). Runs until every DGX list of the four fill-calibrated
# roots is done.
#  * pushes the code once; pushes each fill-calibrated root (config, DGX lists, replay probe targets) once its cluster
#    probe list pr is complete, links the source study's DGX data there, marks it READY;
#  * submits an A12 DGX job whenever a QoS has no job of this user (one job per QoS per user; nothing else is touched):
#    roles of scripts/a12_dgx_job.sh (full = main; medium = help if a main runs, else main; small = lite);
#  * pulls each root's outputs back every 10 minutes (no links, claims or temporary files);
#  * after a complete pull following the DGX marker A12_TRAIN_DONE: A12_TRAIN_SYNCED on the cluster (gate of the CPU
#    lists evr, fr) and that root's CPU replay workers.
#   setsid nohup bash scripts/a12_watch.sh >> /wd/users/s24124/BRACE_A12/logs/a12_watch.log 2>&1 < /dev/null &
# v2 (2026-11-21 09:4x, replaces the running v1 by restart): replay workers with 6 slots (2 threads each fill the
# 12 CPUs; v1's 4 slots used ~7.5 of 12), 25 workers in all; ROLES_SENT carries v1's submissions.
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_A12
D=s24124@dgx-login.iitmandi.ac.in
V=brace_dgx/a12
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
declare -A SRC=([main]='$HOME/brace_dgx/v2/run' [iex]='$HOME/brace_dgx/a11/roots/iex' [chix]='$HOME/brace_dgx/a11/roots/chix'
                [nas40]='$HOME/brace_dgx/a11/roots/nas40')
declare -A RES=([qos_full]="-p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:2 -c 24 --mem=180G"
                [qos_medium]="-p medium-b200 --qos=qos_medium --gres=gpu:nvidia_b200_3g.90gb:2 -c 12 --mem=90G"
                [qos_small]="-p small-b200 --qos=qos_small --gres=gpu:nvidia_b200_1g.45gb:2 -c 6 --mem=45G")
declare -A PER=([qos_full]="P=4" [qos_medium]="P=2" [qos_small]="P=1")      # per GPU and dataset; 2 GPUs per job
declare -A CPUW=([main]=12 [iex]=5 [nas40]=5 [chix]=3)                         # CPU replay workers per root (25 x 12 CPUs = the 300-CPU user cap)
TLIM=${TLIM:-3-00:00:00}
PY=/wd/users/s24124/BRACE/.venv/bin/python
say() { echo "$(date '+%F %T') $*"; }

push_code() {
  $S $D "mkdir -p ~/$V/code ~/$V/logs ~/$V/roots" || return 1
  rsync -a -e "$S" --exclude '__pycache__' "$F/src" "$F/scripts" "$D:$V/code/" && say "code pushed"
}

pr_done() { BRACE_ROOT=$A/$1 $PY $F/scripts/a11_list_status.py $A/$1/logs/jobs_a12_pr.jsonl > /dev/null 2>&1; }

push_ds() {
  local ds=$1 R=$A/$1 src=${SRC[$1]}
  $S $D "mkdir -p ~/$V/roots/$ds/{configs,logs,results/a12,data/processed,checkpoints/policies}" || return 1
  rsync -a -e "$S" "$R/configs/" "$D:$V/roots/$ds/configs/" || return 1
  rsync -a -e "$S" $R/logs/jobs_a12_{f,f2,g,g2,tA,tB,tC}.jsonl "$D:$V/roots/$ds/logs/" || return 1
  rsync -a -e "$S" $R/results/a12/probe_replay_*.json "$D:$V/roots/$ds/results/a12/" || return 1
  $S $D "set -e; R=~/$V/roots/$ds; s=$src; for f in \$s/data/processed/*; do b=\$(basename \$f); [ \$b = fill_eta.json ] && continue; [ -e \$R/data/processed/\$b ] || ln -s \$f \$R/data/processed/\$b; done; for f in \$s/checkpoints/mdqr_ensemble.pt \$s/checkpoints/val_cache_*.pt; do b=\$(basename \$f); [ -e \$R/checkpoints/\$b ] || ln -s \$f \$R/checkpoints/\$b; done; ls \$R/data/processed | wc -l; touch \$R/READY" || return 1
  touch $R/logs/A12_PUSHED
  say "$ds pushed (source $src)"
}

pull_ds() {
  local ds=$1
  rsync -a --no-links -e "$S" --exclude '*.tmp' --exclude '*.tmp.parquet' --exclude '.*.tmp' --exclude '.*.npz' \
    --exclude 'logs/claims/' --exclude 'logs/jobs/' --exclude '.mplcache/' --exclude 'READY' --exclude 'configs/' \
    "$D:$V/roots/$ds/" "$A/$ds/" 2>&1 | grep -v "^$" | tail -n 2
}

gates_ds() {
  local ds=$1 L=$A/$1/logs
  if [ -f $L/A12_TRAIN_DONE ] && [ ! -f $L/A12_TRAIN_SYNCED ]; then
    pull_ds $ds; touch $L/A12_TRAIN_SYNCED; say "$ds: training synced"
    for ((w = 0; w < ${CPUW[$ds]}; w++)); do
      sbatch -J a12-cpu-$ds -p lowpr,week -x "n[36,66,74-79,84,91,105]" -c 12 --export=ALL,ROOT=$ds,LISTS="evr fr",SLOTS=6 \
        $F/scripts/a12_cpu_worker.sbatch | sed "s/^/$ds cpu worker: /"
    done
  fi
}

left() { timeout 120 $S $D "cd ~/$V && python3 code/scripts/a12_left.py"; }

for ds in main iex chix nas40; do                 # the CPU evaluation lists wait for the synced training
  for l in evr fr; do echo "$A/$ds/logs/A12_TRAIN_SYNCED" > $A/$ds/logs/jobs_a12_$l.jsonl.wait; done
done
push_code || { say "code push failed"; exit 1; }
roles_sent=${ROLES_SENT:-0}; last_pull=0          # restart: ROLES_SENT = DGX jobs submitted before
while :; do
  for ds in main nas40 chix iex; do
    [ -f $A/$ds/logs/A12_PUSHED ] && continue
    pr_done $ds && { push_ds $ds || say "$ds push failed (retry next round)"; }
  done
  n_left=$(left); [ -z "$n_left" ] && { say "DGX not reachable"; sleep 120; continue; }
  q=$(timeout 60 $S $D 'squeue -u s24124 -h -o "%i|%j|%q|%T|%k"')
  mine=$(echo "$q" | grep -c '|brace-a12|')
  pushed=$(ls $A/*/logs/A12_PUSHED 2>/dev/null | wc -l)
  if [ "$n_left" -gt 0 ] && [ "$pushed" -gt 0 ]; then
    main_on=$(echo "$q" | grep '|brace-a12|' | grep -c 'main')
    for qos in qos_full qos_medium qos_small; do
      echo "$q" | grep -q "|$qos|" && continue                 # that QoS is in use (by any job of this user)
      case $qos in
        qos_full) role=main;;
        qos_medium) if [ "$main_on" = 0 ]; then role=main; else role=help; fi;;
        qos_small) role=lite;;
      esac
      out=""
      for tl in $TLIM 1-00:00:00; do
        out=$(timeout 60 $S $D "cd ~/$V/code && sbatch -J brace-a12 --comment=$role ${RES[$qos]} -t $tl -o \$HOME/$V/logs/%x_%j.out --export=ALL,ROLE=$role,${PER[$qos]} scripts/a12_dgx_job.sh" 2>&1)
        echo "$out" | grep -q "Submitted batch job" && break
      done
      say "submit $role on $qos (-t $tl): $out"
      echo "$out" | grep -q "Submitted batch job" && { roles_sent=$((roles_sent + 1)); q="$q
x|brace-a12|$qos|PENDING|$role"; [ $role = main ] && main_on=1; }
    done
  fi
  now=$(date +%s)
  if [ $((now - last_pull)) -ge 600 ]; then
    for ds in main nas40 chix iex; do [ -f $A/$ds/logs/A12_PUSHED ] && { pull_ds $ds; gates_ds $ds; }; done
    last_pull=$now
    say "left on the DGX: $n_left; A12 jobs there: $mine"
  fi
  if [ "$n_left" = 0 ] && [ "$mine" = 0 ] && [ $roles_sent -gt 0 ]; then
    for ds in main nas40 chix iex; do pull_ds $ds; gates_ds $ds; done
    say "all DGX A12 lists done, final pull complete"; break
  fi
  sleep 120
done
