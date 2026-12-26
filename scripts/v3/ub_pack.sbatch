#!/bin/bash
#SBATCH -N 1
#SBATCH -t 1-00:00:00
# UrgencyBench packed job: runs the lines of a command file in parallel inside one allocation (QOS: 50 jobs per user).
#   sbatch -c C ub_pack.sbatch CMDFILE P      each line: ROOT SCRIPT ARGS...   (P processes at a time, OMP threads each = C/P)
# Exit code: 0 only if every line exited 0. Per-line logs: <CMDFILE>.logs/<n>.out
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}/code
A=/wd/users/s24124/BRACE_v2/review_A13
CMDS=$1; P=${2:-1}; T=$(( ${SLURM_CPUS_PER_TASK:-1} / P )); [ $T -lt 1 ] && T=1
LOGD=$CMDS.logs
fs_wait() { for i in $(seq 90); do mkdir -p "$1" 2>/dev/null && touch "$1/.alive" 2>/dev/null && return 0; sleep 60; done; return 1; }
fs_wait $LOGD    # the shared FUSE file system drops for minutes at a time
for i in $(seq 90); do [ -s "$CMDS" ] && NL=$(grep -c . "$CMDS" 2>/dev/null) && [ "${NL:-0}" -gt 0 ] && break; sleep 60; done
[ "${NL:-0}" -gt 0 ] || { echo "command file $CMDS unreadable or empty"; exit 1; }
echo "$(hostname) $(date '+%F %T') device=${UB_DEVICE:-cpu} gpus=${CUDA_VISIBLE_DEVICES:-none} commit=$(git -C $V rev-parse --short HEAD) pack=$CMDS P=$P threads=$T lines=$(wc -l < $CMDS)"
run() {
  n=$1; shift; ROOT=$1; shift
  fs_wait $LOGD
  if [ "${UB_DEVICE:-cpu}" = cpu ]; then GPU=""; else IFS=, read -ra GL <<< "${JOB_GPUS:-0}"; GPU=${GL[$(( n % ${#GL[@]} ))]}; fi
  ( export BRACE_ROOT=$ROOT PYTHONPATH=$V/src:$A/scripts:$V/scripts/v3 BRACE_DEVICE=${UB_DEVICE:-cpu} CUDA_VISIBLE_DEVICES=$GPU \
           TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=$T A13_OUT="${A13_OUT:-${V%/code}/out}" \
           A13_TRAIN_CKPT="${V%/code}/trained/links"
    cd "$V/scripts/v3" && echo "$(hostname) $(date '+%F %T') root=$ROOT $*" && \
    "${BRACE_PYTHON:-/wd/users/s24124/BRACE/.venv/bin/python}" -u "$@"; rc=$?; echo "$(date '+%F %T') exit $rc"; exit $rc ) \
    > $LOGD/$n.out 2>&1
  rc=$?; echo $rc > $LOGD/$n.rc; echo "$(date '+%F %T') line $n exit $rc: $*"; return $rc
}
JOB_GPUS=${CUDA_VISIBLE_DEVICES:-}
export -f run fs_wait; export V A T LOGD JOB_GPUS
n=0
rm -f $LOGD/*.rc
while read -r line; do
  [ -z "$line" ] && continue
  n=$((n+1))
  while [ $(jobs -rp | wc -l) -ge $P ]; do sleep 2; done
  run $n $line &
done < $CMDS
wait
[ "$n" -eq "$NL" ] || echo "read $n of $NL lines"
ok=$(cat $LOGD/*.rc 2>/dev/null | grep -c '^0$')
echo "$(date '+%F %T') pack done: $ok of $n lines exit 0"; [ "$ok" -eq "$n" ] && [ "$n" -eq "$NL" ]
