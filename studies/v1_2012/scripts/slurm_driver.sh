#!/bin/bash
#SBATCH -J brace_driver
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 1-12:00:00
#SBATCH -o /wd/users/s24124/BRACE/logs/slurm_driver_%j.out
# Main driver under SLURM: remaining training -> evaluation -> special analyses -> report.
# Runs its own job slots on the allocated GPU(s); any brace_worker job (scripts/slurm_worker.sh) shares
# the same queues through logs/claims and the run registry and follows the phases via the job lists.
# Idempotent: re-submit after any interruption and it continues where it stopped.
cd /wd/users/s24124/BRACE || exit 1
PY=.venv/bin/python
export HF_HOME=$PWD/.hfcache TRANSFORMERS_CACHE=$PWD/.hfcache BRACE_HEAVY_REGEX=""
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0}"
SLOTS=""
for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done   # jobs per GPU
SLOTS=${SLOTS_OVERRIDE:-$SLOTS}           # explicit slot list, e.g. 1,1,1,1,0,0 when one GPU is throttled
OUT=logs/resume_all.out
echo "START $(date '+%F %T') driver=$(hostname) job=$SLURM_JOB_ID slots=$SLOTS" | tee -a $OUT
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader

$PY -u scripts/resume_train.py --slots "$SLOTS" > logs/phase_train_driver.out 2>&1
rc=$?; echo "TRAIN_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/run_all.py eval --gpus "$SLOTS" --per-gpu 1 > logs/phase_eval.out 2>&1
rc=$?; echo "EVAL_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/run_all.py special --gpus "$SLOTS" --per-gpu 1 > logs/phase_special.out 2>&1
rc=$?; echo "SPECIAL_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/make_report.py > logs/phase_report.out 2>&1
rc=$?; echo "REPORT_DONE $(date +%T) rc=$rc" | tee -a $OUT
$PY -u scripts/build_report_md.py > logs/phase_report_md.out 2>&1
rc=$?; echo "ALL_DONE $(date +%T) rc=$rc" | tee -a $OUT
