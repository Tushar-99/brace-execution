#!/bin/bash
# GPU usage + running BRACE jobs on every node this pipeline uses.
#   scripts/gpu_status.sh            nodes of your running SLURM jobs + this node
#   scripts/gpu_status.sh n70 n71    specific nodes
#   watch -n 30 scripts/gpu_status.sh   refresh every 30 s
cd /wd/users/s24124/BRACE || exit 1
NODES="$*"
[ -z "$NODES" ] && NODES="$(hostname -s) $(squeue -u "$USER" -h -t R -o '%N' | sort -u | tr '\n' ' ')"

remote() {   # run on node $1 (ssh; this node directly)
  if [ "$1" = "$(hostname -s)" ]; then bash -c "$2"; else
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR "$1" "$2"; fi
}

for n in $NODES; do
  echo "================ $n ================"
  remote "$n" '
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,fan.speed,clocks.sm \
      --format=csv,noheader 2>/dev/null | awk -F", " "{printf \"GPU %s  util %-5s mem %s/%s  temp %sC  fan %-5s clock %s\n\",\$1,\$2,\$3,\$4,\$5,\$6,\$7}"
    echo "-- GPU processes (all users):"
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader 2>/dev/null | while IFS=", " read -r bus pid mem; do
      idx=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -i "${bus#00000000:}" | cut -d, -f1)
      echo "   GPU${idx:-?} pid $pid $(ps -o user=,etime= -p $pid 2>/dev/null) $mem  $(ps -o comm= -p $pid 2>/dev/null)"
    done
    echo "-- BRACE jobs (gpu, elapsed, run id):"
    for p in $(pgrep -u '"$USER"' -f "^[^ ]*python[^ ]* -u -m brace[.]exp[.]job"); do
      g=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep "^CUDA_VISIBLE_DEVICES=" | cut -d= -f2)
      c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
      r=$(echo "$c" | grep -oE "\"rid\": \"[^\"]+\"" | cut -d\" -f4)
      [ -z "$r" ] && r=$(echo "$c" | grep -oE "\"(method|family|tag)\": \"[^\"]*\"|\"seed\": [0-9]+" | cut -d" " -f2 | tr -d "\"" | paste -sd" ")
      echo "   GPU$g  $(ps -o etime= -p $p | tr -d " ")  $r"
    done' 2>/dev/null || echo "   (cannot reach $n)"
done

echo "================ progress ================"
squeue -u "$USER" -o '%i %j %T %M %N %b' 2>/dev/null
.venv/bin/python - 2>/dev/null <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import run_jobs as R
from brace.utils.common import run_done
for name in ("resume", "eval", "eval_e8k", "special"):
    p = Path(f"logs/jobs_{name}.jsonl")
    if not p.exists():
        continue
    jobs = [json.loads(l) for l in open(p) if l.strip()]
    rids = [("train" if j["kind"] == "train" else "calls", R.job_rid(j)) for j in jobs]
    done = sum(run_done(e, r) for e, r in rids)
    run = sum((not run_done(e, r)) and R._claim_alive(r) for e, r in rids)
    print(f"{'training' if name == 'resume' else name:9s} done {done}/{len(rids)}  running {run}")
EOF
grep -E 'START|_DONE' logs/resume_all.out 2>/dev/null | tail -3
