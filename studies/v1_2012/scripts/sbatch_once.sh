#!/bin/bash
# sbatch_once.sh JOBNAME sbatch-args... : submit unless a job with that name is queued; the SLURM controller sometimes
# answers "Unexpected message received" although the job was accepted, so check squeue before every retry.
name=$1; shift
for i in 1 2 3 4 5 6; do
  q=$(squeue -h -u "$USER" -n "$name" -o %i 2>/dev/null) && [ -n "$q" ] && { echo "$name queued as $q"; exit 0; }
  out=$(sbatch -J "$name" "$@" 2>&1); echo "$out" | grep -q 'Submitted batch job' && { echo "$name: $out"; exit 0; }
  sleep 15
done
echo "$name: could not confirm submission"; exit 1
