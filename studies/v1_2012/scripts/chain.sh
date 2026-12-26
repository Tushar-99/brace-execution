#!/bin/bash
# Background driver: waits for train params, then runs the remaining phases end to end.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until [ -f data/processed/sim_params_train.pt ]; do
  if grep -q "Traceback" logs/calib_w0.out logs/calib_w1.out 2>/dev/null; then echo "CALIB_FAILED"; exit 1; fi
  sleep 20
done
echo "TRAIN_PARAMS_READY $(date +%T)"
CUDA_VISIBLE_DEVICES=1 $PY -u scripts/calibrate.py test val hivol > logs/calib_eval.out 2>&1 &
P1=$!
$PY -u scripts/run_all.py prior --gpus 0 > logs/phase_prior.out 2>&1
echo "PRIOR_DONE $(date +%T) rc=$?"
CUDA_VISIBLE_DEVICES=1 $PY -c "import sys; sys.path.insert(0,'src'); from brace.utils.common import load_config; from brace.data.tardis import build_crypto_params; build_crypto_params(load_config())" > logs/calib_crypto.out 2>&1 &
P2=$!
# start the merged queue on GPU 0 now; GPU 1 joins after the evaluation simulators are calibrated
$PY -u scripts/run_all.py simtrain --gpus 0 --per-gpu 2 > logs/phase_simtrain_g0.out 2>&1 &
P3=$!
wait $P1; echo "EVAL_SIMS_DONE $(date +%T)"; wait $P2; echo "CRYPTO_DONE $(date +%T)"
$PY -u scripts/run_all.py simtrain --gpus 1 --per-gpu 2 > logs/phase_simtrain_g1.out 2>&1
wait $P3
echo "SIMTRAIN_DONE $(date +%T)"
$PY -u scripts/run_all.py eval --gpus 0,1 --per-gpu 2 > logs/phase_eval.out 2>&1
echo "EVAL_DONE $(date +%T)"
$PY -u scripts/run_all.py special --gpus 0,1 --per-gpu 2 > logs/phase_special.out 2>&1
echo "SPECIAL_DONE $(date +%T)"
$PY -u scripts/make_report.py > logs/phase_report.out 2>&1
echo "REPORT_DONE $(date +%T)"
