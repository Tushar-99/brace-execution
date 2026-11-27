#!/bin/bash
# n65 helper (light): once the cluster calibration is complete, send the bundle to the DGX, submit the B200 job, start
# it (READY) and keep results synced back.   setsid nohup bash scripts/v2_after_calib.sh >> logs/after_calib.log 2>&1 &
F=/wd/users/s24124/BRACE_v2/full_implementation
D=s24124@dgx-login.iitmandi.ac.in
cd "$F" || exit 1
echo "$(date '+%F %T') waiting for V2_CALIB_DONE"
until grep -qs V2_CALIB_DONE logs/calib_assemble_*.out; do
  if grep -qs -E 'Traceback|calibrate.py.*Error' logs/calib_assemble_*.out && ! squeue -h -u s24124 -n v2-calC | grep -q .; then
    echo "$(date '+%F %T') calibration assembly failed; not sending anything"; exit 1; fi
  sleep 120
done
echo "$(date '+%F %T') calibration done; building the DGX bundle"
bash scripts/v2_dgx_bundle.sh || { echo "bundle failed"; exit 1; }
ssh -o BatchMode=yes $D 'cd ~/brace_dgx/v2 && sbatch code/scripts/v2_dgx_job.sh && sleep 2 && touch READY && squeue -u s24124 -n brace-v2 -o "%i %T %R"'
echo "$(date '+%F %T') DGX job submitted; starting the sync loop"
exec bash scripts/v2_dgx_sync.sh
