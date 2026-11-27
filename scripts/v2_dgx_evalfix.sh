#!/bin/bash
# v2: evaluation simulators rebuilt after the FB -> META symbol fix (2026-11-18). Runs as an overlap step of the 2-GPU
# DGX job $JOB (joins its MPS server). Waits for the corrected FB events (run/logs/FB_FIX_SYNCED, written by the n65
# chain), rebuilds sim_params_{test,oot} (tables + test-period residual), sim_params_hivol (never written before: the
# step was killed at the 48 GB limit of the slice job) and the per-day tables of the test / later-test days, then opens
# the evaluation gate (run/logs/V2_EVAL_READY). sim_params_val is kept: its FB slice is wrong but unused (validation
# uses the training stocks only, and the ES-family snapshot selection of running training jobs reads that file).
set -o pipefail
V=$HOME/brace_dgx/v2; J=${JOB:?}
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_$J/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_$J/log
PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
L=$V/run/logs; R=$V/run/results/calibration; P=$V/run/data/processed
say() { echo "$(date "+%F %T") [evalfix] $*" | tee -a $L/dgx_v2.log; }
cd $V/code || exit 1
until [ -f $L/FB_FIX_SYNCED ]; do sleep 60; done
say "corrected FB events in place; rebuilding the evaluation simulators"
mkdir -p $R/superseded $P/superseded
for f in theta_fit_test theta_fit_oot theta_fit_day_2025-12-08; do
  [ -f $R/$f.json ] && mv $R/$f.json $R/superseded/$f.pre_symbolfix.json
done
[ -f $P/sim_params_day_2025-12-08.pt ] && mv $P/sim_params_day_2025-12-08.pt $P/superseded/sim_params_day_2025-12-08.pre_symbolfix.pt
touch $L/.evalfix_start
run() { local g=$1 n=$2; shift 2; CUDA_VISIBLE_DEVICES=$g $PY -u "$@" > $L/dgx_evalfix_$n.out 2>&1; local e=$?; say "$n exit $e"; return $e; }
( run 0 testoot scripts/calibrate.py test eval:oot && run 0 hivol scripts/calibrate.py hivol ) & p1=$!
run 1 days scripts/v2_day_tables.py & p2=$!
wait $p1; e1=$?; wait $p2; e2=$?
ok=1
for f in sim_params_test sim_params_oot sim_params_hivol; do
  [ $P/$f.pt -nt $L/.evalfix_start ] || { say "$f not rebuilt"; ok=0; }
done
grep -q V2_DAY_TABLES_DONE $L/dgx_evalfix_days.out || { say "day tables incomplete"; ok=0; }
if [ $ok = 1 ] && [ $e1 = 0 ] && [ $e2 = 0 ]; then
  touch $L/V2_EVAL_READY; say "evaluation gate open (V2_EVAL_READY)"
else
  say "rebuild incomplete: gate stays closed"
fi
