#!/bin/bash
# Run by the supervisor every 3 minutes: keeps the Nasdaq 2025 study (BRACE_N25) moving. Resubmits the calibration job
# and the training/evaluation workers when they are no longer queued but their stage is not finished (at most 8 times
# each; every stage is cached or claimed, so a resubmitted job continues where the last one stopped).
R=/wd/users/s24124/BRACE_N25
q() { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l; }
n() { local c; c=$(grep -c "$1" $R/logs/hook_resubmits.log 2>/dev/null); echo "${c:-0}"; }
say() { echo "$(date '+%F %T') HOOK $*"; echo "$(date '+%F %T') $*" >> $R/logs/hook_resubmits.log; }
[ -f $R/data/processed/events_GOOG.parquet ] || exit 0
# workers whose dependency failed would wait forever
for j in $(squeue -u "$USER" -h -n n25_work -t PD -o "%i %r" 2>/dev/null | awk '$2=="DependencyNeverSatisfied"{print $1}'); do scancel $j; say "cancelled stuck worker $j"; done
if [ ! -f $R/results/prior/kappa_range.json ] || [ ! -f $R/data/processed/sim_params_oot.pt ]; then
  if [ "$(q n25_calib)" = 0 ] && [ "$(q n25_data)" = 0 ] && [ "$(n calibration)" -lt 8 ]; then
    say "resubmit calibration: $(sbatch -w n72 --gres=gpu:2 -c 8 --export=ALL,N25_GPU=1 scripts/n25_calibrate.sh 2>&1)"
  fi
elif ! grep -qs "N25_ev_DONE" $R/logs/slurm_work_*.out; then
  if [ "$(q n25_work)" = 0 ] && [ "$(n worker)" -lt 8 ]; then
    say "resubmit worker n72: $(sbatch -w n72 --gres=gpu:2 -c 12 --export=ALL,N25_GPUS=1 scripts/n25_worker.sh 2>&1)"
    say "resubmit worker n69: $(sbatch -w n69 --gres=gpu:1 -c 4 scripts/n25_worker.sh 2>&1)"
    say "resubmit worker n71: $(sbatch -w n71 --gres=gpu:1 -c 4 scripts/n25_worker.sh 2>&1)"
  fi
fi
# when the evaluation list is finished: run the registered analysis once (results/n25/summary.json)
if grep -qs "N25_ev_DONE" $R/logs/slurm_work_*.out && [ "$(q n25_work)" = 0 ] && [ ! -f $R/results/n25/summary.json ] && [ "$(n analysis)" -lt 3 ]; then
  say "analysis: $(BRACE_ROOT=$R PYTHONPATH=src .venv/bin/python -m brace.exp.n25_analysis 2>&1 | grep -v Warning | tail -1)"
  say "verification: $(.venv/bin/python scripts/n25_verify.py $R 2>&1 | tail -1)"
  say "report: $(.venv/bin/python scripts/n25_report.py $R 2>&1 | grep -v Warning | tail -1)"
fi
# ---- part 2, method search (configs/n25_search.yaml): keep workers alive, then analyse once ev2 is finished
if [ -f $R/logs/jobs_n25_ev2.jsonl ] && [ ! -f $R/logs/PART2_DONE ] && ! grep -qs "N25_ev2_DONE" $R/logs/slurm_srch_*.out; then
  # one GTX 1080 Ti worker per node (evaluations need them). Jobs held after launch failures are released; a node
  # without any search job gets a new one (only successful submissions count towards the limit of 8 per node)
  for j in $(squeue -u "$USER" -h -n n25_srch -t PD -o "%i %r" 2>/dev/null | awk '$2 ~ /[Hh]eld/ && $2 != "JobHeldAdmin" {print $1}'); do
    scontrol release $j 2>/dev/null && say "released held search worker $j"
  done
  for nd in n72 n69 n71; do
    [ -f $R/logs/DGX_SYNC_ON ] && break     # part 2 is evaluated on the DGX: no second evaluation path on the cluster
    if ! squeue -u "$USER" -h -n n25_srch -o "%n %N" 2>/dev/null | grep -qw $nd && [ "$(n "search-worker $nd: Submitted")" -lt 8 ]; then
      case $nd in n72) o="--gres=gpu:2 -c 12 --export=ALL,N25_GPUS=1" ;; *) o="--gres=gpu:1 -c 4" ;; esac
      say "resubmit search-worker $nd: $(sbatch -t 20:00:00 -w $nd $o scripts/n25_worker2.sh 2>&1)"
    fi
  done
fi
for j in $(squeue -u "$USER" -h -n n25_srch -t PD -o "%i %r" 2>/dev/null | awk '$2=="DependencyNeverSatisfied"{print $1}'); do scancel $j; say "cancelled stuck search worker $j"; done
if [ ! -f $R/logs/PART2_DONE ] && grep -qs "N25_ev2_DONE" $R/logs/slurm_srch_*.out && [ "$(q n25_srch)" = 0 ] && [ ! -f $R/results/n25_search/summary.json ] && [ "$(n search-analysis)" -lt 3 ]; then
  say "search-analysis: $(BRACE_ROOT=$R PYTHONPATH=src .venv/bin/python -m brace.exp.n25_search 2>&1 | grep -v Warning | tail -1)"
  say "search-verification: $(.venv/bin/python scripts/n25_verify.py $R 2>&1 | tail -1)"
  say "search-report: $(.venv/bin/python scripts/n25_report.py $R 2>&1 | grep -v Warning | tail -1)"
fi
# ---- Tardis free first-of-month files: the free tier has a transfer limit. When it is hit, the downloader writes
# the reset time to _limit_until and stops; start one download stream again after that time, until _complete exists.
T=/wd/users/s24124/BRACE/data/raw/tardis
if [ -d $T ] && [ ! -f $T/_complete ] && ! pgrep -u "$USER" -f "download_crypto.sh tardis" >/dev/null; then
  until=$(cat $T/_limit_until 2>/dev/null || echo 0)
  if [ "$(date +%s)" -gt "${until:-0}" ] && [ "$(n tardis-retry)" -lt 12 ]; then
    say "tardis-retry: start (limit reset $(date -d @${until:-0} '+%F %T'))"
    (cd /wd/users/s24124/BRACE && setsid nohup scripts/download_crypto.sh tardis >> logs/crypto_download.log 2>&1 < /dev/null &)
  fi
fi
# ---- part 2 on the DGX (job 8602 on dgx-login): copy every search run finished on the cluster to the DGX copy of the
# study (policy first, then its registry record, which the DGX treats as "trained"); on while logs/DGX_SYNC_ON exists
if [ -f $R/logs/DGX_SYNC_ON ]; then
  DS="ssh -o BatchMode=yes -o ConnectTimeout=15"; DD=s24124@dgx-login.iitmandi.ac.in:brace_dgx/work/BRACE_N25
  mkdir -p $R/logs/dgx_synced
  for f in $R/results/runs/train/*.json; do
    r=$(basename $f .json)
    case $r in a2c@qr_*|lnac@qr_*|ddqn_place@qr_*|cma@qr_*|cem@qr_*|ga@qr_*|ppo_cma@qr_*|ppo_cem@qr_*|ppo_ga@qr_*|a2c_es@qr_*|a2c_cma@qr_*|a2c_cem@qr_*|ppo_es@qrr_*|brace_es@qrr_*|ac_es@qr_*|ac_cma@qr_*|ac_cem@qr_*|ac_ga@qr_*|a11@qr_*|ac_budget@qrr_*) ;; *) continue ;; esac
    [ -f $R/logs/dgx_synced/$r ] && continue
    grep -q '"status": "done"' $f || continue
    if rsync -a -e "$DS" $R/checkpoints/policies/$r.pt $DD/checkpoints/policies/ && rsync -a -e "$DS" $f $DD/results/runs/train/; then
      touch $R/logs/dgx_synced/$r; say "dgx-sync $r"
    else say "dgx-sync FAILED $r"; fi
  done
fi
# ---- stage D: the fresh-stock simulator (built on the cluster in BRACE_N25F) goes to the DGX as sim_params_fresh.pt
FZ=/wd/users/s24124/BRACE_N25F
if [ -f $R/logs/DGX_SYNC_ON ] && [ ! -f $R/logs/dgx_synced/sim_params_fresh ] && grep -qs FRESH_SIM_DONE $FZ/logs/slurm_fresh_*.out \
   && [ -f $FZ/data/processed/sim_params_test.pt ]; then
  DS="ssh -o BatchMode=yes -o ConnectTimeout=15"; DD=s24124@dgx-login.iitmandi.ac.in:brace_dgx/work/BRACE_N25
  if rsync -a -e "$DS" $FZ/data/processed/sim_params_test.pt $DD/data/processed/.sim_params_fresh.tmp \
     && $DS s24124@dgx-login.iitmandi.ac.in 'mv ~/brace_dgx/work/BRACE_N25/data/processed/.sim_params_fresh.tmp ~/brace_dgx/work/BRACE_N25/data/processed/sim_params_fresh.pt' < /dev/null; then
    cp -p $FZ/data/processed/sim_params_test.pt $R/data/processed/sim_params_fresh.pt
    touch $R/logs/dgx_synced/sim_params_fresh; say "dgx-sync sim_params_fresh"
  else say "dgx-sync FAILED sim_params_fresh"; fi
fi
# ---- DGX keeper: part 2 on the DGX B200 always has a job (running or queued) until dgx_run.sh reports DGX_DONE; the
# job script is resumable. When the DGX run is done, its results are copied to /wd/users/s24124/BRACE_N25_P2.
if [ -f $R/logs/DGX_SYNC_ON ]; then
  DX="ssh -o BatchMode=yes -o ConnectTimeout=15 s24124@dgx-login.iitmandi.ac.in"
  st=$($DX 'echo "$(squeue -u $USER -h -n n25-part2 | wc -l) $(grep -c DGX_DONE ~/brace_dgx/work/dgx_run.log 2>/dev/null)"' 2>/dev/null < /dev/null)
  read dq dd <<< "$st"
  if [ -n "$st" ] && [ "$dq" = 0 ] && [ "${dd:-0}" = 0 ] && [ "$(n "dgx-resubmit: Submitted")" -lt 6 ]; then
    say "dgx-resubmit: $($DX 'cd ~/brace_dgx && touch READY && sbatch -p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:1 -c 24 --mem=150G -t 12:00:00 dgx_job.sh' 2>&1 < /dev/null)"
  fi
  P2=/wd/users/s24124/BRACE_N25_P2
  if [ "${dd:-0}" -gt 0 ] && [ ! -f $P2/FETCHED ]; then
    mkdir -p $P2 && rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=15" s24124@dgx-login.iitmandi.ac.in:brace_dgx/work/dgx_results.tar.gz $P2/ \
      && tar -xzf $P2/dgx_results.tar.gz -C $P2 && date '+%F %T' > $P2/FETCHED && say "dgx results fetched to $P2"
  fi
fi
# ---- stage D (configs/n25_search.yaml, stage_d), unattended until BRACE_N25_P2D/FINISHED exists:
#  (1) cluster training (list t7c): when no n25_d worker is queued in two readings in a row while runs are unfinished,
#      the dead workers' claims of the unfinished runs are removed and one GP100 worker is submitted (at most 3 tries);
#  (2) DGX evaluation: a stage-D job is resubmitted if none is queued before STAGE_D_DONE_E (at most 3), and a job that
#      holds the GPU after a failed attempt is released for a retry after 10 minutes (touch READY_D, at most 3);
#  (3) when STAGE_D_DONE_E exists: scripts/n25_stage_d_finish.sh (fetch, cluster re-check, checker, merged report).
D4=/wd/users/s24124/BRACE_N25_P2D
if [ -f $R/logs/jobs_n25_t7c.jsonl ] && [ ! -f $D4/FINISHED ]; then
  undone=$(.venv/bin/python - $R <<'PYEOF' 2>/dev/null
import json, sys
R = sys.argv[1]
for l in open(f"{R}/logs/jobs_n25_t7c.jsonl"):
    j = json.loads(l); r = f"{j['method']}@{j['family']}_s{j['seed']}"
    try: ok = json.load(open(f"{R}/results/runs/train/{r}.json")).get("status") == "done"
    except Exception: ok = False
    if not ok: print(r)
PYEOF
)
  if out=$(squeue -u "$USER" -h -n n25_d 2>/dev/null); then
    if [ -z "$out" ] && [ -n "$undone" ]; then
      c=$(( $(cat $R/logs/.t7c_noworker 2>/dev/null || echo 0) + 1 )); echo $c > $R/logs/.t7c_noworker
      if [ $c -ge 2 ] && [ "$(n "stageD-train-resubmit")" -lt 3 ]; then
        for r in $undone; do [ -f "$R/logs/claims/$r.claim" ] && rm -f "$R/logs/claims/$r.claim"; done
        nd=n76; [ "$(n "stageD-train-resubmit")" -ge 1 ] && nd=n77
        say "stageD-train-resubmit $nd ($(echo $undone | wc -w) runs unfinished): $(sbatch -w $nd --gres=gpu:1 -c 8 --export=ALL,SLOTS_PER_GPU=3 scripts/n25_worker_d.sh 2>&1)"
        echo 0 > $R/logs/.t7c_noworker
      fi
    else echo 0 > $R/logs/.t7c_noworker; fi
  fi
  DX="ssh -o BatchMode=yes -o ConnectTimeout=15 s24124@dgx-login.iitmandi.ac.in"
  st=$($DX 'bash ~/brace_dgx/stage_d_state.sh' 2>/dev/null < /dev/null)
  read sq sd sf <<< "$st"
  if [ -n "$st" ] && [ "${sd:-0}" = 0 ]; then
    if [ "$sq" = 0 ] && [ "$(n "stageD-dgx-resubmit")" -lt 3 ]; then
      say "stageD-dgx-resubmit: $($DX 'cd ~/brace_dgx && touch READY_D && sbatch -J n25-stageD-e -p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:1 -c 24 --mem=180G -t 12:00:00 --export=ALL,ROLE=E,STAGE_D_SCRIPT=stage_d_eval.sh,K1=8,K2=4 ~/brace_dgx/stage_d_job.sh' 2>&1 < /dev/null)"
    elif [ "$sf" = 1 ] && [ "$(n "stageD-dgx-retry")" -lt 3 ]; then
      $DX 'touch ~/brace_dgx/READY_D' < /dev/null && say "stageD-dgx-retry: READY_D touched after a failed attempt"
    fi
  fi
  if [ "${sd:-0}" -gt 0 ] && [ ! -d $D4/.lock ] && [ "$(n "stage-D finish: FAILED")" -lt 3 ]; then
    say "stageD-finish: launching scripts/n25_stage_d_finish.sh"
    setsid nohup bash scripts/n25_stage_d_finish.sh > /dev/null 2>&1 < /dev/null &
  fi
fi
# ---- IEX DEEP+ pipeline of 2026-11-14: raw days are fetched on n65 (scripts/iex_fetch.sh, the only node with a fast
# internet link; not supervised here: n36 cannot ssh to n65), filtered and converted on CPU nodes. Resubmit the filter
# or convert worker if it is gone while work remains (squeue errors are ignored, at most 4 resubmits each).
B=/wd/users/s24124/BRACE; XG=n66,n69,n70,n71,n72,n74,n75,n76,n77,n78,n79,n83,n84
if [ -d $B/data/iex/stage ]; then
  if ls $B/data/iex/stage/*.pcap.gz >/dev/null 2>&1 || [ ! -f $B/data/iex/stage/_fetch_finished ]; then
    if out=$(squeue -u "$USER" -h -n iex-filter 2>/dev/null) && [ -z "$out" ] && [ "$(n iex-filter-resubmit)" -lt 4 ]; then
      say "iex-filter-resubmit: $(cd $B && sbatch -p week -x $XG -c 6 -t 4-00:00:00 -J iex-filter -o logs/iex_filter_%j.out scripts/iex_filter_worker2.sh 2>&1)"
    fi
  fi
  pend=0; for f in $B/data/iex/deepplus/*.done; do [ -e "$f" ] || continue; d=$(basename $f .done)
    [ -f $B/data/iex/lobster/_done_${d:0:4}-${d:4:2}-${d:6:2} ] || { pend=1; break; }; done
  if [ $pend = 1 ] && out=$(squeue -u "$USER" -h -n iex-convert,iex-convert-1,iex-convert-2 2>/dev/null) && [ -z "$out" ] && [ "$(n iex-convert-resubmit)" -lt 4 ]; then
    say "iex-convert-resubmit: $(cd $B && sbatch -p lowpr,week -x $XG -c 4 -t 4-00:00:00 -J iex-convert -o logs/iex_convert_%j.out scripts/iex_convert2.sh 2>&1)"
  fi
fi
