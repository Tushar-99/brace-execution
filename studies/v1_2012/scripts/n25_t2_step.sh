#!/bin/bash
# Run the hybrid training list (t2) as an extra step inside a running n25 worker allocation, without waiting for the
# long control runs of t1 (the hybrids only need the finished stack@qr policies).
#   setsid nohup srun --jobid=<worker job> --overlap -n1 scripts/n25_t2_step.sh <slots per gpu> >> BRACE_N25/logs/t2_step_<job>.out 2>&1 &
cd /wd/users/s24124/BRACE || exit 1
export BRACE_ROOT=/wd/users/s24124/BRACE_N25 PYTHONPATH=src BRACE_HEAVY_REGEX=""
N=${1:-2}
G=${N25_GPUS:-${CUDA_VISIBLE_DEVICES%%,*}}
SLOTS=""; for ((k = 0; k < N; k++)); do SLOTS+="${SLOTS:+,}$G"; done
echo "t2 step $(hostname) $(date '+%F %T') slots=$SLOTS"
.venv/bin/python -u scripts/run_jobs.py $BRACE_ROOT/logs/jobs_n25_t2.jsonl --gpus "$SLOTS" --per-gpu 1 --no-barrier
echo "T2_STEP_DONE $(date '+%F %T')"
