#!/bin/bash
# Start evaluating already-trained policies while the last training runs finish, as an extra step inside a
# running SLURM allocation. Chunks that contain untrained policies fail and are completed by the regular
# eval phase later (outputs are per policy, so nothing is evaluated twice).
# Usage: scripts/launch_early_eval.sh <jobid> <slot list, e.g. 1,1> [tag, default early]
cd /wd/users/s24124/BRACE || exit 1
JOB=${1:?jobid}; SLOTS=${2:?slots}; TAG=${3:-early}
setsid nohup srun --jobid="$JOB" --overlap -n1 -c2 --export=ALL bash -c "
  cd /wd/users/s24124/BRACE && export HF_HOME=\$PWD/.hfcache TRANSFORMERS_CACHE=\$PWD/.hfcache
  .venv/bin/python -u scripts/run_all.py eval --no-barrier --tag _${TAG}_\$(hostname -s) --gpus $SLOTS --per-gpu 1 \
    > logs/phase_eval_${TAG}_\$(hostname -s).out 2>&1" > logs/slurm_${TAG}_eval_$JOB.out 2>&1 < /dev/null &
echo "$TAG eval launched in job $JOB with slots $SLOTS"
