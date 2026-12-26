#!/bin/bash
# Launch the BRACE driver (scripts/slurm_driver.sh) as an extra step inside a running SLURM allocation,
# detached from the terminal. Usage: scripts/launch_driver_step.sh <jobid> [slot list, e.g. 1,1,1,1,0,0]
cd /wd/users/s24124/BRACE || exit 1
JOB=${1:?usage: launch_driver_step.sh <jobid> [slots]}
export SLOTS_OVERRIDE=${2:-}
N=$(ls logs/slurm_driver_step*.out 2>/dev/null | wc -l)
OUT=logs/slurm_driver_step$((N + 1)).out
setsid nohup srun --jobid="$JOB" --overlap -n1 -c10 --export=ALL bash scripts/slurm_driver.sh > "$OUT" 2>&1 < /dev/null &
echo "driver step launched in job $JOB, slots=${SLOTS_OVERRIDE:-default}, log $OUT"
