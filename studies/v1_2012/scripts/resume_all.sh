#!/bin/bash
# Resume driver: remaining training runs -> evaluation -> special analyses -> report.
# Every phase is idempotent (completed runs / outputs are skipped), so this script can be re-run after
# any interruption. Launch it detached from the editor session, e.g.
#   setsid nohup scripts/resume_all.sh > logs/resume_all.out 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=.venv/bin/python
# one GPU id per concurrent job slot: 3 on GPU 1, 2 on GPU 0 (GPU 0 is thermally throttled and shared)
export SLOTS=${SLOTS:-1,1,1,0,0}
# slow jobs only on GPU 1
export BRACE_HEAVY_GPUS=${BRACE_HEAVY_GPUS:-1}
export BRACE_HEAVY_REGEX=${BRACE_HEAVY_REGEX:-'^(a3@|a4@|rambo@|brace|(stack|a11)@(hawkes|sdhawkes|gen)_|eval_e5_(hawkes|sdhawkes|gen)_|e13_posthoc|e14$|e12_sobol)'}
export HF_HOME=${HF_HOME:-$PWD/.hfcache} TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$PWD/.hfcache}
mkdir -p logs

echo "START $(date '+%F %T') slots=$SLOTS"
$PY -u scripts/resume_train.py --slots "$SLOTS" > logs/phase_train_resume.out 2>&1
rc=$?; echo "TRAIN_DONE $(date +%T) rc=$rc"
$PY -u scripts/run_all.py eval --gpus "$SLOTS" --per-gpu 1 > logs/phase_eval.out 2>&1
rc=$?; echo "EVAL_DONE $(date +%T) rc=$rc"
$PY -u scripts/run_all.py special --gpus "$SLOTS" --per-gpu 1 > logs/phase_special.out 2>&1
rc=$?; echo "SPECIAL_DONE $(date +%T) rc=$rc"
$PY -u scripts/make_report.py > logs/phase_report.out 2>&1
rc=$?; echo "REPORT_DONE $(date +%T) rc=$rc"
$PY -u scripts/build_report_md.py > logs/phase_report_md.out 2>&1
rc=$?; echo "ALL_DONE $(date +%T) rc=$rc"
