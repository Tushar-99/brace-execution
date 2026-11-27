#!/bin/bash
#SBATCH -N 1
#SBATCH -t 3-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_A12/logs/a12_gpu_%j.out
# Amendment A12, cluster copies BRACE_A12/<ds>_cl (scripts/a12_make_mirror.py; 2026-11-21, DGX login node unreachable):
# the DGX lists of scripts/a12_dgx_job.sh (main: f2 -> g2; every root: tA -> tB -> tC -> ev, fd) on cluster GPUs, same
# code, lists, settings and seeds. P lanes per GPU; a lane asks scripts/a12_gpu_next.py for the next list (roots in the
# order DSL = priority, a list once the lists it depends on are finished) and runs it with one slot and no barrier
# (claims share the jobs between lanes and nodes), so a long job holds one slot only. 2 CPUs per lane (job.py uses
# 2 torch threads). MPS=1 (default): the lanes share each GPU through a CUDA MPS daemon of this job (as on the DGX).
#   sbatch -J a12-gpu -p gpuq -w n69 --gres=gpu:2 -c 12 --export=ALL,DSL="nas40 chix iex main",P=3 scripts/a12_gpu_worker.sbatch
F=/wd/users/s24124/BRACE_v2/full_implementation
A=/wd/users/s24124/BRACE_A12
export PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
PY=$BRACE_PY
DSL=${DSL:-"nas40 chix iex main"}; P=${P:-3}
G=${CUDA_VISIBLE_DEVICES:-0}
say() { echo "$(date '+%F %T') [a12-gpu $SLURM_JOB_ID $(hostname -s)] $*" | tee -a $A/logs/a12_gpu.log; }
cd $F || exit 1
if [ "${MPS:-1}" = 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a12cl_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a12cl_$SLURM_JOB_ID/log
  mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  nvidia-cuda-mps-control -d && say "MPS on"
fi
say "start: GPUs $G ($(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | xargs)), cpus $SLURM_CPUS_PER_TASK, P=$P, roots $DSL, RAM $(free -g | awk '/Mem:/{print $2}') GB"

lane() {   # lane <gpu> <k>
  local g=$1 k=$2 nx ds l rc idle=0
  while :; do
    nx=$($PY scripts/a12_gpu_next.py $DSL 2>> $A/logs/a12_gpu_next.err); rc=$?
    [ $rc = 3 ] && { say "lane $k (gpu $g): every list finished"; return; }
    if [ -z "$nx" ]; then
      [ $idle = 0 ] && say "lane $k (gpu $g): waiting (no list with free jobs)"
      idle=1; sleep 60; continue
    fi
    idle=0; set -- $nx; ds=$1; l=$2
    say "lane $k (gpu $g): $ds $l"
    BRACE_ROOT=$A/${ds}_cl $PY -u scripts/run_jobs.py $A/${ds}_cl/logs/jobs_a12_$l.jsonl --gpus $g --per-gpu 1 --no-barrier \
      >> $A/${ds}_cl/logs/a12_gpu_${SLURM_JOB_ID}_${k}_$l.out 2>&1
    sleep 5
  done
}

k=0
for g in ${G//,/ }; do
  for ((i = 0; i < P; i++)); do lane $g $k & k=$((k + 1)); sleep 20; done
done
wait
[ "${MPS:-1}" = 1 ] && echo quit | nvidia-cuda-mps-control
say "job ends"
