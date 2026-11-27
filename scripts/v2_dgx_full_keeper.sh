#!/bin/bash
# Keeps the DGX working on BRACE v2 until every list is done (run/logs/V2_ALL_DONE; user, 2026-11-18: use all
# available compute). One runner job per QOS (the per-user limit): two full B200s (qos_full) and, once the original
# slice job 9270 has ended, a 3g.90gb slice (qos_medium); the small-slice job is queued separately. Each time a
# runner job ends, submits a new one (scripts/v2_dgx_helper.sh): 4-day limit first; if the scheduler holds it (node
# planned for other users' pending jobs), shorter limits that fit before their planned start.
# Runs on n65 (ssh / sleep only). Log: logs/dgx_full_keeper.log
D=s24124@dgx-login.iitmandi.ac.in; S="ssh -o BatchMode=yes -o ConnectTimeout=30"
LOG=/wd/users/s24124/BRACE_v2/full_implementation/logs/dgx_full_keeper.log
H=/home/s24124/brace_dgx/v2/code/scripts/v2_dgx_helper.sh
say() { echo "$(date '+%F %T') $*" >> $LOG; }
keep() {   # $1 partition, $2 sbatch options, $3 exports
  local part=$1 opts=$2 exp=$3 t jid st
  $S $D "squeue -h -u s24124 -p $part -o %i | grep -q ." && return 0
  for t in 4-00:00:00 2-00:00:00 1-00:00:00 16:00:00 12:00:00 8:00:00 5:00:00; do
    jid=$($S $D "cd ~/brace_dgx/v2 && sbatch --parsable $opts -t $t --export=ALL,$exp $H" 2>>$LOG)
    [ -z "$jid" ] && { say "$part: submit failed ($t)"; return 1; }
    sleep 150
    st=$($S $D "squeue -h -j $jid -o %T")
    [ "$st" = RUNNING ] && { say "$part: job $jid running, limit $t"; return 0; }
    say "$part: job $jid $st with limit $t: cancelled, trying shorter"; $S $D "scancel $jid"; sleep 10
  done
}
say "keeper v2 start (pid $$)"
while true; do
  $S $D 'test -f ~/brace_dgx/v2/run/logs/V2_ALL_DONE' && { say "V2_ALL_DONE: keeper stops"; exit 0; }
  keep full-b200 "-J brace-v2-full -p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:2 -c 24 --mem=190G" "DO_SP=1,PT=5,PE=6"
  keep medium-b200 "-J brace-v2-med -p medium-b200 --qos=qos_medium --gres=gpu:nvidia_b200_3g.90gb:1 -c 12 --mem=46G" "DO_SP=0,PT=5,PE=5"
  sleep 300
done
