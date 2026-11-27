#!/bin/bash
# A9a finisher (n65, ssh / sleep only): waits for the six price-move fit parts of the forty stocks on the DGX
# (scripts/v2_market.py fitpart ho40 {test,oot} k 3), merges them, writes sim_params_ho40_{test,oot}.pt, puts them in the
# DGX run folder (opens list ev4 there: marker A9_HO40_READY), copies simulators and fit records to /wd and opens the
# CPU replay checks of the forty stocks (marker logs/A9_HO40_SIM).   setsid nohup bash scripts/a9_ho40_finish.sh &
F=/wd/users/s24124/BRACE_v2/full_implementation; D=s24124@dgx-login.iitmandi.ac.in; S="ssh -o BatchMode=yes -o ConnectTimeout=30"
LOG=$F/logs/a9_ho40_finish.log; say() { echo "$(date '+%F %T') $*" >> $LOG; }
say "start"
until [ "$($S $D 'grep -l V2_MARKET_FITPART_DONE ~/brace_dgx/v2/run/logs/dgx_ho40_fit_*_*.out 2>/dev/null | wc -l')" = 6 ]; do
  sleep 120
done
say "six fit parts done"
$S $D 'cd ~/brace_dgx/v2/code && export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 && P=$HOME/brace_dgx/work/BRACE/.venv/bin/python &&
  $P -I -u scripts/v2_market.py fitmerge ho40 2>&1 | grep -v Warning &&
  srun --jobid=9316 --overlap -n1 env CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_9316/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_9316/log $P -I -u scripts/v2_market.py fit ho40 2>&1 | grep -v Warning &&
  cp -p data/processed/sim_params_ho40_test.pt data/processed/sim_params_ho40_oot.pt ~/brace_dgx/v2/run/data/processed/ &&
  touch ~/brace_dgx/v2/run/logs/A9_HO40_READY && echo READY' >> $LOG 2>&1 || { say "merge / fit FAILED"; exit 1; }
say "DGX: simulators in place, A9_HO40_READY"
mkdir -p $F/markets/ho40/results/calibration
rsync -a -e "$S" "$D:brace_dgx/v2/code/data/processed/sim_params_ho40_*.pt" $F/data/processed/ >> $LOG 2>&1 &&
rsync -a -e "$S" "$D:brace_dgx/v2/code/markets/ho40/results/calibration/" $F/markets/ho40/results/calibration/ >> $LOG 2>&1 &&
touch $F/logs/A9_HO40_SIM && say "local: simulators and fit records copied, A9_HO40_SIM"
