#!/bin/bash
# crontab (every 10 min): resubmit the supervisor job if it is not queued or running.
#   */10 * * * * /wd/users/s24124/BRACE/scripts/keepalive_cron.sh  # BRACE_KEEPALIVE
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH
cd /wd/users/s24124/BRACE || exit 1
[ -f logs/KEEPALIVE_OFF ] && exit 0
if [ -z "$(squeue -u "$USER" -h -n brace_keep 2>/dev/null)" ]; then
  echo "$(date '+%F %T') cron: supervisor not in queue -> $(sbatch scripts/slurm_keepalive.sh 2>&1)" >> logs/keepalive.log
fi
