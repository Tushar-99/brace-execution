#!/bin/bash
#SBATCH -J n25_work
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_N25/logs/slurm_work_%j.out
# Nasdaq 2025 study, step 3: training (stage 1, then the hybrids of stage 2) and evaluation. Any number of these
# workers can run at once on GTX 1080 Ti nodes; they share the job lists through the claims in BRACE_N25/logs.
#   sbatch -w n72 --gres=gpu:2 -c 12 --export=ALL,N25_GPUS=1 scripts/n25_worker.sh
#   sbatch -w n69 --gres=gpu:1 -c 4 scripts/n25_worker.sh
cd /wd/users/s24124/BRACE || exit 1
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src BRACE_HEAVY_REGEX=""
PY=.venv/bin/python
R=$BRACE_ROOT/logs
until [ -f $BRACE_ROOT/results/prior/kappa_range.json ] && [ -f $BRACE_ROOT/data/processed/sim_params_oot.pt ]; do sleep 60; done
IFS=: read -ra G <<< "${N25_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""; for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "n25 worker $(hostname) $(date '+%F %T') slots=$SLOTS"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
# N25_ROLE=train: training only, on any GPU model (evaluations need one GPU model for common random numbers)
if [ "$N25_ROLE" = train ]; then LISTS="t1 t2"; else LISTS="t1 t2 ev"
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "1080 Ti" || { echo "evaluations need a GTX 1080 Ti node"; exit 1; }; fi
[ -f $R/jobs_n25_ev.jsonl ] || $PY -m brace.exp.n25 lists
for L in $LISTS; do
  $PY -u scripts/run_jobs.py $R/jobs_n25_$L.jsonl --gpus "$SLOTS" --per-gpu 1
  echo "N25_${L}_DONE $(date '+%F %T')"
done
