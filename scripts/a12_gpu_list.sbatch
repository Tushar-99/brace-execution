#!/bin/bash
#SBATCH -N 1
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_A12/logs/a12_gpul_%j.out
# A12: run GPU lists of one study root on a cluster GPU node (2026-11-23: to finish the DGX copy's main evaluation after
# releasing the DGX; evaluation through brace.exp.job is bit-identical across GPU types, tested 2026-11-12).
# ROOT = folder under BRACE_A12 (e.g. main), LISTS = lists in order (e.g. "ev fd"), P = processes per GPU; CUDA MPS shared.
#   sbatch -J a12-gpul -p gpuq -w n69 --gres=gpu:2 -c 12 --export=ALL,ROOT=main,LISTS="ev fd",P=3 scripts/a12_gpu_list.sbatch
F=/wd/users/s24124/BRACE_v2/full_implementation
R=/wd/users/s24124/BRACE_A12/$ROOT
export BRACE_ROOT=$R PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a12l_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a12l_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
G=${CUDA_VISIBLE_DEVICES:-0}
cd $F || exit 1
echo "$(date '+%F %T') $(hostname -s) root $ROOT lists $LISTS gpus $G P=${P:-3}"
for l in $LISTS; do
  $BRACE_PY -u scripts/run_jobs.py $R/logs/jobs_a12_$l.jsonl --gpus "$G" --per-gpu ${P:-3} --no-barrier >> $R/logs/a12_gpul_${SLURM_JOB_ID}_$l.out 2>&1
  echo "$(date '+%F %T') list $l: $(BRACE_ROOT=$R $BRACE_PY scripts/a11_list_status.py $R/logs/jobs_a12_$l.jsonl)"
done
echo quit | nvidia-cuda-mps-control
