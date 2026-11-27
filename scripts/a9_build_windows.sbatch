#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH -t 0-06:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a9_windows_%A_%a.out
# A9b: builds the cached episode windows of one replay set (results/replay_windows/<set>_2048.npz; deterministic in the
# set spec) before the CPU evaluation workers start, one set per array task (memory: one set's events at a time).
#   sbatch -p lowpr,week -x "n[36,66,74-79,84]" --array=0-9 --export=ALL,SETS="rp_test rp_oot ..." scripts/a9_build_windows.sbatch
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $F || exit 1
export BRACE_ROOT=$F PYTHONPATH=$F/src BRACE_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
read -ra S <<< "$SETS"; s=${S[$SLURM_ARRAY_TASK_ID]}
echo "$(date '+%F %T') $s on $(hostname)"
/wd/users/s24124/BRACE/.venv/bin/python -I -u -c "
import sys; sys.path.insert(0, '$F/src')
from brace.utils.common import load_config
from brace.exp.evaluation import eval_sets
from brace.replay.replay import cached_windows
cfg = load_config(); w = cached_windows(cfg, eval_sets(cfg)['$s'], 2048)
print('$s', int(w['meta'][:, 2].sum()), 'events, max', int(w['meta'][:, 2].max()), 'per episode', flush=True)
" 2>&1 | grep -v Warning
echo "$(date '+%F %T') done"
