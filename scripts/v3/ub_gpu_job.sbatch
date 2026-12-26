#!/bin/bash
#SBATCH -p gpuq
#SBATCH -t 2-00:00:00
# UrgencyBench GPU node job (PLAN_V6 amendment 5): sbatch --gres=gpu:G -c C -w NODE ub_gpu_job.sbatch POOL CLAIMS_DIR LOGS_DIR [PMAX]
echo "$(hostname) $(date '+%F %T') job $SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES cpus=$SLURM_CPUS_PER_TASK pool=$1"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
/wd/users/s24124/BRACE/.venv/bin/python -u /wd/users/s24124/brace_v3/code/scripts/v3/ub_gpu_launch.py "$1" "$2" "$3" "${4:-$SLURM_CPUS_PER_TASK}"
