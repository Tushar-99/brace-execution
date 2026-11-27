#!/bin/bash
# Send the v2 code and the calibrated simulators to the DGX (no shared file system): ~/brace_dgx/v2/{code,run}.
# Run on n65 after calibration (needs data/processed/sim_params_*.pt, day tables, prior, kappa range, job lists).
#   bash scripts/v2_dgx_bundle.sh
set -euo pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
D=s24124@dgx-login.iitmandi.ac.in
cd "$F"
[ -f logs/jobs_v2_ev_dgx.jsonl ] || BRACE_ROOT=$F /wd/users/s24124/BRACE/.venv/bin/python -I -c "import sys; sys.path.insert(0,'src'); import runpy; sys.argv=['v2','lists']; runpy.run_module('brace.exp.v2', run_name='__main__')"
mkdir -p dgx
tar -cf dgx/v2_code.tar --exclude='__pycache__' src scripts/run_jobs.py scripts/v2_dgx_run.sh scripts/v2_dgx_job.sh
tar -cf dgx/v2_run.tar configs data/processed/sim_params_train.pt data/processed/sim_params_val.pt \
  data/processed/sim_params_test.pt data/processed/sim_params_hivol.pt data/processed/sim_params_oot.pt \
  data/processed/day_tables_train.pt $(ls data/processed/sim_params_day_*.pt) checkpoints/prior.pt results/prior \
  logs/jobs_v2_t1.jsonl logs/jobs_v2_t2.jsonl logs/jobs_v2_ev_dgx.jsonl
sha256sum dgx/v2_code.tar dgx/v2_run.tar > dgx/SHA256SUMS
ssh -o BatchMode=yes $D 'mkdir -p ~/brace_dgx/v2/code ~/brace_dgx/v2/run ~/brace_dgx/v2/logs_slurm'
scp -q dgx/v2_code.tar dgx/v2_run.tar dgx/SHA256SUMS $D:brace_dgx/v2/
ssh -o BatchMode=yes $D 'cd ~/brace_dgx/v2 && sha256sum -c SHA256SUMS | sed "s/^/  /" && tar -xf v2_code.tar -C code && tar -xf v2_run.tar -C run && mkdir -p run/logs run/results run/checkpoints && echo DGX_BUNDLE_OK'
