#!/bin/bash
# A13: run a pool task file inside an allocation obtained with salloc. Since 2026-11-27 ~22:38 the cluster controller
# fails to launch batch scripts (sbatch: "I/O error writing script/environment to file"; queued batch jobs bounce
# back to BeginTime), while salloc allocations and srun steps work. Detached; releases its allocation when done.
#   setsid nohup bash alloc_pool.sh TASKFILE [CPUS] [PAR] [NAME] &
A=/wd/users/s24124/BRACE_v2/review_A13
TF=$(readlink -f "$1"); C=${2:-12}; P=${3:-6}; NAME=${4:-a13alloc}
LOG=$A/logs/pool/alloc_$(basename $TF .txt)
out=$(salloc -p lowpr,week -x "n[36,66,74-79,84,105,154]" -c $C -t 2-00:00:00 --no-shell -J $NAME 2>&1)
id=$(echo "$out" | grep -o "Granted job allocation [0-9]*" | awk '{print $4}')
[ -z "$id" ] && { echo "$(date '+%F %T') no allocation for $TF: $out" > $LOG.err; exit 1; }
echo "$(date '+%F %T') allocation $id on $(squeue -h -j $id -o %N) for $TF" > $LOG.alloc
srun --jobid=$id --overlap -n 1 -c $C bash $A/scripts/run_pool.sbatch $TF $P > ${LOG}_$id.out 2>&1
echo "$(date '+%F %T') step exit $? for $TF" >> $LOG.alloc
scancel $id
