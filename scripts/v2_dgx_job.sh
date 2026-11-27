#!/bin/bash
#SBATCH -J brace-v2
#SBATCH -p full-b200
#SBATCH --qos=qos_full
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH -c 32
#SBATCH -t 4-00:00:00
#SBATCH -o /home/s24124/brace_dgx/v2/logs_slurm/%x_%j.out
# BRACE v2 on one B200 (one GPU, leaving the user's other project room in the queue). Runs v2_dgx_run.sh whenever
# ~/brace_dgx/v2/READY is (re)touched; after a failure the job keeps the GPU and waits for READY to be touched again.
# Ends by itself once ~/brace_dgx/v2/run/logs/V2_DGX_DONE exists (same path v2_dgx_run.sh writes; tested).
V=/home/s24124/brace_dgx/v2
echo "[$(date)] job $SLURM_JOB_ID on $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
last=0
for attempt in 1 2 3 4 5 6; do
  [ -f $V/run/logs/V2_DGX_DONE ] && break
  until [ -f $V/READY ] && [ "$(stat -c %Y $V/READY)" -gt "$last" ]; do sleep 15; done
  last=$(stat -c %Y $V/READY)
  echo "[$(date)] attempt $attempt"
  K=${K:-14} bash $V/code/scripts/v2_dgx_run.sh
  [ -f $V/run/logs/V2_DGX_DONE ] && { echo "[$(date)] v2 run finished"; break; }
  echo "[$(date)] v2 run incomplete (attempt $attempt); keeping the GPU until READY is touched again"
done
echo "[$(date)] job finished"
