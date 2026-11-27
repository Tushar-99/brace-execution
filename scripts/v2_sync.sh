#!/bin/bash
# Two-way sync cluster <-> DGX for the hybrid run (n65, light, every 5 minutes):
#   push: calibration fits made on the cluster, the cached price-move fit, extra-market simulators
#   pull: everything the DGX produces (fits, simulators, prior, policies, run registry, episodes, results, logs)
#   setsid nohup bash scripts/v2_sync.sh >> logs/sync.log 2>&1 &
F=/wd/users/s24124/BRACE_v2/full_implementation
D=s24124@dgx-login.iitmandi.ac.in
R=brace_dgx/v2/run
S="ssh -o BatchMode=yes"
while :; do
  rsync -a -e "$S" --include='residual.pt' --include='boot0.pt' --include='mdqr.pt' --include='knn_abm_occ.pt' --exclude='*' "$F/data/processed/fits/" "$D:$R/data/processed/fits/" 2>&1 | tail -n 1
  rsync -a -e "$S" --include='theta_fit_train.json' --exclude='*' "$F/results/calibration/" "$D:$R/results/calibration/" 2>&1 | tail -n 1
  rsync -a -e "$S" --include='sim_params_untouched_*.pt' --include='sim_params_iex_*.pt' --include='sim_params_chix_*.pt' --include='sim_params_crypto_*.pt' --exclude='*' "$F/data/processed/" "$D:$R/data/processed/" 2>&1 | tail -n 1
  for d in data/processed/fits checkpoints results; do
    mkdir -p "$F/$d"
    rsync -a -e "$S" --exclude='*.tmp' --exclude='replay_windows' "$D:$R/$d/" "$F/$d/" 2>&1 | tail -n 1
  done
  rsync -a -e "$S" --include='sim_params_*.pt' --include='day_tables_train.pt' --exclude='*' "$D:$R/data/processed/" "$F/data/processed/" 2>&1 | tail -n 1
  mkdir -p "$F/logs/dgx"; rsync -a -e "$S" --exclude='claims' "$D:$R/logs/" "$F/logs/dgx/" 2>&1 | tail -n 1
  echo "$(date '+%F %T') synced: fits $(ls $F/data/processed/fits 2>/dev/null | tr '\n' ' '); policies $(ls $F/checkpoints/policies 2>/dev/null | wc -l); episodes $(find $F/results/episodes -name '*.parquet' 2>/dev/null | wc -l)"
  [ -f "$F/logs/dgx/V2_ALL_DONE" ] && { echo "all lists done, final sync complete"; break; }
  sleep 300
done
