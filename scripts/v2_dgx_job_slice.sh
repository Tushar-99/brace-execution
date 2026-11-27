#!/bin/bash
#SBATCH -J brace-v2
#SBATCH -p medium-b200
#SBATCH --qos=qos_medium
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH -c 12
#SBATCH -t 4-00:00:00
#SBATCH -o /home/s24124/brace_dgx/v2/logs_slurm/%x_%j.out
# BRACE v2 on one 3g.90gb MIG slice of a B200 (12 CPUs: the per-job CPU limit). Runs v2_dgx_pipeline.sh whenever
# ~/brace_dgx/v2/READY is (re)touched; after a failure it keeps the slice and waits for READY to be touched again.
V=/home/s24124/brace_dgx/v2
echo "[$(date)] job $SLURM_JOB_ID on $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
last=0
for attempt in 1 2 3 4 5 6; do
  [ -f $V/run/logs/V2_DGX_DONE ] && break
  until [ -f $V/READY ] && [ "$(stat -c %Y $V/READY)" -gt "$last" ]; do sleep 15; done
  last=$(stat -c %Y $V/READY)
  echo "[$(date)] attempt $attempt"
  K=${K:-5} bash $V/code/scripts/v2_dgx_pipeline.sh
  [ -f $V/run/logs/V2_DGX_DONE ] && { echo "[$(date)] v2 pipeline finished"; break; }
  echo "[$(date)] pipeline incomplete (attempt $attempt); keeping the slice until READY is touched again"
done
echo "[$(date)] job finished"
