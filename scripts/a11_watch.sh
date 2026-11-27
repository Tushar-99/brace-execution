#!/bin/bash
# Amendment A11 watcher (n65, light: ssh + rsync, no compute). Runs until every DGX list of the three datasets is done.
#  * pushes the code once, and each dataset's books + config to the DGX once its config is final (iex, chix at once;
#    nas40 after logs/A11_NAS40_CONFIG_DONE), then marks it READY there;
#  * submits an A11 job whenever a DGX QoS has room (one job per QoS per user, up to 2 GPUs each; the user's other
#    jobs are never touched): roles main / help / lite of scripts/a11_dgx_job.sh;
#  * pulls each dataset's outputs back every 10 minutes (no symlinks, no claims, no temporary files);
#  * after a complete pull that follows the DGX markers A11_CALIB_DONE / A11_TRAIN_DONE, writes A11_CALIB_SYNCED /
#    A11_TRAIN_SYNCED on the cluster (gates of the CPU replay lists evxr / evr, fr), links the main study's policies
#    (tag nas) and submits the CPU replay workers of that dataset.
#   setsid nohup bash scripts/a11_watch.sh >> logs/a11_watch.log 2>&1 < /dev/null &
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_A11
D=s24124@dgx-login.iitmandi.ac.in
V=brace_dgx/a11
S="ssh -o BatchMode=yes -o ConnectTimeout=20"
PY=/wd/users/s24124/BRACE/.venv/bin/python
declare -A RES=([qos_full]="-p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:2 -c 24 --mem=180G"
                [qos_medium]="-p medium-b200 --qos=qos_medium --gres=gpu:nvidia_b200_3g.90gb:2 -c 12 --mem=90G"
                [qos_small]="-p small-b200 --qos=qos_small --gres=gpu:nvidia_b200_1g.45gb:2 -c 6 --mem=45G")
declare -A PER=([qos_full]="P=7,PD=3" [qos_medium]="P=5,PD=2" [qos_small]="P=2,PD=2")   # per GPU; 2 GPUs per job
TLIM=${TLIM:-3-00:00:00}
CPU_WORKERS=${CPU_WORKERS:-6}
say() { echo "$(date '+%F %T') $*"; }

push_code() {
  $S $D "mkdir -p ~/$V/code ~/$V/logs ~/$V/roots ~/$V/books" || return 1
  rsync -a -e "$S" --exclude '__pycache__' "$F/src" "$F/scripts" "$D:$V/code/" && say "code pushed"
}

push_ds() {          # books of the dataset's assets and days, then its config; READY on the DGX
  local ds=$1 R=$A/$1 lst
  lst=$(mktemp -p "$R/logs" books.XXXX)
  $PY -c "
import yaml; c = yaml.safe_load(open('$R/configs/base.yaml'))['data']
print(c['itch_dir'])
for tk in c['assets']:
    for d in c['days']:
        print(f\"{tk}_{d['date']}_lob10.npz\")" > "$lst" || return 1
  local src; src=$(head -1 "$lst"); tail -n +2 "$lst" > "$lst.files"
  $S $D "mkdir -p ~/$V/books/$ds ~/$V/roots/$ds/logs ~/$V/roots/$ds/results ~/$V/roots/$ds/data/processed ~/$V/roots/$ds/checkpoints/policies" || return 1
  rsync -aL -e "$S" --files-from="$lst.files" "$src/" "$D:$V/books/$ds/" || return 1
  rsync -a -e "$S" "$R/configs" "$R/docs" "$D:$V/roots/$ds/" || return 1
  $S $D "touch ~/$V/roots/$ds/READY" || return 1
  touch "$R/logs/A11_PUSHED"
  say "$ds pushed: $(wc -l < "$lst.files") books from $src"
}

pull_ds() {
  local ds=$1
  rsync -a --no-links -e "$S" --exclude '*.tmp' --exclude '*.tmp.parquet' --exclude '.*.tmp' --exclude '.*.npz' \
    --exclude 'logs/claims/' --exclude 'logs/jobs/' --exclude 'checkpoints/policies/*_nas_s*.pt' --exclude '.mplcache/' --exclude 'READY' \
    "$D:$V/roots/$ds/" "$A/$ds/" 2>&1 | grep -v "^$" | tail -n 2
}

gates_ds() {         # cluster-side markers and CPU replay workers, after a complete pull following a DGX marker
  local ds=$1 L=$A/$1/logs
  if [ -f $L/A11_CALIB_DONE ] && [ ! -f $L/A11_CALIB_SYNCED ]; then
    pull_ds $ds; touch $L/A11_CALIB_SYNCED; say "$ds: calibration synced"
    echo "$L/A11_CALIB_SYNCED" > $L/jobs_a11_evxr.jsonl.wait
    echo "$L/A11_TRAIN_SYNCED" > $L/jobs_a11_evr.jsonl.wait
    echo "$L/A11_TRAIN_SYNCED" > $L/jobs_a11_fr.jsonl.wait
    (cd $F && BRACE_ROOT=$A/$ds PYTHONPATH=$F/src $PY -m brace.exp.a11 link_nas $F/checkpoints/policies 2>&1 | tail -n 1)
    for ((w = 0; w < CPU_WORKERS; w++)); do
      sbatch -J a11-cpu-$ds -p lowpr,week -x "n[36,66,74-79,84,91,105]" -c 8 --export=ALL,DS=$ds,SLOTS=3 \
        $F/scripts/a11_cpu_worker.sbatch | sed "s/^/$ds cpu worker: /"
    done
  fi
  if [ -f $L/A11_TRAIN_DONE ] && [ ! -f $L/A11_TRAIN_SYNCED ]; then
    pull_ds $ds; touch $L/A11_TRAIN_SYNCED; say "$ds: training synced"
  fi
}

left() { timeout 120 $S $D "cd ~/$V && python3 code/scripts/a11_left.py"; }

push_code || { say "code push failed"; exit 1; }
roles_sent=0; last_pull=0
while :; do
  for ds in iex chix nas40; do
    [ -f $A/$ds/logs/A11_PUSHED ] && continue
    [ $ds = nas40 ] && [ ! -f $A/nas40/logs/A11_NAS40_CONFIG_DONE ] && continue
    push_ds $ds || say "$ds push failed (retry next round)"
  done
  n_left=$(left); [ -z "$n_left" ] && { say "DGX not reachable"; sleep 120; continue; }
  q=$(timeout 60 $S $D 'squeue -u s24124 -h -o "%i|%j|%q|%T|%k"')
  mine=$(echo "$q" | grep -c '|brace-a11|')
  if [ "$n_left" -gt 0 ]; then
    main_on=$(echo "$q" | grep '|brace-a11|' | grep -c 'main')
    calib=$(timeout 60 $S $D "ls ~/$V/roots/*/logs/A11_CALIB_DONE 2>/dev/null | wc -l")
    for qos in qos_full qos_medium qos_small; do
      echo "$q" | grep -q "|$qos|" && continue                 # that QoS is in use (by any job of this user)
      # roles (scripts/a11_dgx_job.sh): 2 full B200s = main; 2 medium slices = main if no main runs, else help (after a
      # calibration); 2 small slices = lite (data + calibration one dataset at a time, then the shorter trainings)
      case $qos in
        qos_full) role=main;;
        qos_medium) if [ "$main_on" = 0 ]; then role=main; else role=help; fi;;
        qos_small) role=lite;;
      esac
      [ $role = help ] && { [ "${calib:-0}" -gt 0 ] || continue; }
      [ $role != main ] && [ "$n_left" -lt 30 ] && continue      # slice jobs only while much work is left
      out=""
      for tl in $TLIM 1-00:00:00; do               # the QoS is free here, so a refusal is the time limit: try 24 h
        out=$(timeout 60 $S $D "cd ~/$V/code && sbatch -J brace-a11 --comment=$role ${RES[$qos]} -t $tl -o \$HOME/$V/logs/%x_%j.out --export=ALL,ROLE=$role,${PER[$qos]} scripts/a11_dgx_job.sh" 2>&1)
        echo "$out" | grep -q "Submitted batch job" && break
      done
      say "submit $role on $qos (-t $tl): $out"
      echo "$out" | grep -q "Submitted batch job" && { roles_sent=$((roles_sent + 1)); q="$q
x|brace-a11|$qos|PENDING|$role"; [ $role = main ] && main_on=1; }
    done
  fi
  now=$(date +%s)
  if [ $((now - last_pull)) -ge 600 ]; then
    for ds in iex chix nas40; do [ -f $A/$ds/logs/A11_PUSHED ] && { pull_ds $ds; gates_ds $ds; }; done
    last_pull=$now
    say "left on the DGX: $n_left; A11 jobs there: $mine"
  fi
  if [ "$n_left" = 0 ] && [ "$mine" = 0 ] && [ $roles_sent -gt 0 ]; then
    for ds in iex chix nas40; do pull_ds $ds; gates_ds $ds; done
    say "all DGX A11 lists done, final pull complete"; break
  fi
  sleep 120
done
