#!/bin/bash
#SBATCH -p lowpr
#SBATCH -t 2-00:00:00
# UrgencyBench CPU node job: sbatch -c C ub_pool_cpu.sbatch POOL CLAIMS_DIR LOGS_DIR [PMAX]   (lines from a shared pool)
echo "$(hostname) $(date '+%F %T') job $SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK pool=$1"
export UB_POOLS_FILE=${UB_POOLS_FILE:-/users/home/s24124/ub_fallback/supervise/pools.txt}
cd /wd/users/s24124/brace_v3 || cd /tmp
/wd/users/s24124/BRACE/.venv/bin/python -u /wd/users/s24124/brace_v3/code/scripts/v3/ub_pool_cpu.py "$1" "$2" "$3" "${4:-$SLURM_CPUS_PER_TASK}"
