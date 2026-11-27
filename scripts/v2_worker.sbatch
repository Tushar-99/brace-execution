#!/bin/bash
#SBATCH -p gpuq
#SBATCH -N 1
#SBATCH -t 2-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/worker_%j.out
# v2 worker: training (t1, then t2) and evaluation (ev), resumable, any number at once (claims in logs/claims).
# Evaluations only on GTX 1080 Ti nodes (one GPU model for common random numbers); V2_ROLE=train skips them.
#   sbatch -J v2-work -w n69 --gres=gpu:1 -c 6 scripts/v2_worker.sbatch
#   sbatch -J v2-work -w n74 --gres=gpu:1 -c 6 --export=ALL,V2_ROLE=train scripts/v2_worker.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F PYTHONPATH=$F/src BRACE_HEAVY_REGEX="" BRACE_PY=/wd/users/s24124/BRACE/.venv/bin/python
PY=$BRACE_PY
until [ -f $F/results/prior/kappa_range.json ] && [ -f $F/data/processed/day_tables_train.pt ] && grep -q V2_DAY_TABLES_DONE $F/logs/calib_assemble_*.out 2>/dev/null; do sleep 60; done
IFS=: read -ra G <<< "${V2_GPUS:-${CUDA_VISIBLE_DEVICES//,/:}}"
SLOTS=""; for g in "${G[@]}"; do for ((k = 0; k < ${SLOTS_PER_GPU:-3}; k++)); do SLOTS+="${SLOTS:+,}$g"; done; done
echo "v2 worker $(hostname) $(date '+%F %T') slots=$SLOTS role=${V2_ROLE:-all}"
nvidia-smi --query-gpu=index,name,temperature.gpu --format=csv,noheader
# Training and most evaluations run on the DGX (scripts/v2_dgx_*.sh); the cluster workers run the realism / impact
# jobs (sp) and, once every trained policy has been synced back from the DGX, the extra-market evaluations (ev_cl).
[ -f logs/jobs_v2_ev_cl.jsonl ] || $PY -m brace.exp.v2 lists
$PY -u scripts/run_jobs.py logs/jobs_v2_sp.jsonl --gpus "$SLOTS" --per-gpu 1; echo "V2_sp_DONE $(date '+%F %T')"
until $PY - <<'PYEOF'
import json, sys
from pathlib import Path
R = Path("/wd/users/s24124/BRACE_v2/full_implementation")
miss = []
for L in ("t1", "t2"):
    for l in open(R / "logs" / f"jobs_v2_{L}.jsonl"):
        j = json.loads(l); tag = j.get("tag", "")
        rid = f"{j['method']}@{j.get('family', 'qrr')}{('_' + tag) if tag else ''}_s{j.get('seed', 0)}"
        if not (R / "checkpoints" / "policies" / f"{rid}.pt").exists():
            miss.append(rid)
print(f"{len(miss)} policies not synced yet", flush=True)
sys.exit(1 if miss else 0)
PYEOF
do sleep 300; done
for m in untouched iex chix crypto; do until ls data/processed/sim_params_${m}_test.pt >/dev/null 2>&1; do sleep 120; done; done
$PY -u scripts/run_jobs.py logs/jobs_v2_ev_cl.jsonl --gpus "$SLOTS" --per-gpu 1; echo "V2_ev_cl_DONE $(date '+%F %T')"
