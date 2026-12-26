#!/bin/bash
#SBATCH -J brace_finish
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 8:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_finish_%j.out
# Final phases: special analyses (E0 DDQN, E6 prior divergence, E7 traces, E12 Sobol, E13 post-hoc adversaries,
# E14 scaling, E15 replay, F23-F25 data) and the report (metrics, figures, tables, REPORT_numbers.md).
#   sbatch scripts/slurm_finish.sh                               driver (runs everything)
#   sbatch --export=ALL,MODE=helper scripts/slurm_finish.sh      helper (shares the special job list, then exits)
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0}"
SLOTS=""
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
OUT=logs/finish.out
echo "$(date '+%F %T') ${MODE:-driver} on $(hostname -s) slots=$SLOTS" | tee -a $OUT

if [ "${MODE:-driver}" = helper ]; then
  f=logs/jobs_special.jsonl
  until [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 20 ]; do
    grep -q FINISH_DONE $OUT 2>/dev/null && exit 0
    sleep 30
  done
  $PY -u scripts/run_jobs.py "$f" --gpus "$SLOTS" --per-gpu 1
  exit 0
fi

$PY -u scripts/run_all.py special --gpus "$SLOTS" --per-gpu 1 > logs/phase_special.out 2>&1
rc=$?; echo "SPECIAL_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/make_report.py > logs/phase_report.out 2>&1
rc=$?; echo "REPORT_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/build_report_md.py > logs/phase_report_md.out 2>&1
rc=$?; echo "FINISH_DONE $(date +%T) rc=$rc" | tee -a $OUT
