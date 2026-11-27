#!/bin/bash
# Amendment A10 (configs/v2_prereg.yaml) on a DGX B200 slice. Submit (DGX login node, from ~/brace_dgx/v2/code):
#   sbatch -J brace-a10 -p medium-b200 --qos=qos_medium --gres=gpu:nvidia_b200_3g.90gb:1 -c 12 --mem=90G -t 12:00:00 \
#          -o ~/brace_dgx/v2/logs_slurm/%x_%j.out --export=ALL,ROLE=main scripts/a10_dgx_job.sh
#   sbatch -J brace-a10 -p small-b200 --qos=qos_small --gres=gpu:nvidia_b200_1g.45gb:1 -c 6 --mem=45G -t 12:00:00 \
#          -o ~/brace_dgx/v2/logs_slurm/%x_%j.out --export=ALL,ROLE=help scripts/a10_dgx_job.sh
# ROLE=main: runner A trains stack@qrr (t10), writes run/logs/A10_T10_DONE once all five policies exist, then evaluates
#   them on every simulator set of brace (ev10) and runs their fill diagnostics (fd10q); runner B runs the fill
#   diagnostics of the fixed policies (fd10).
# ROLE=help: one runner, fd10 -> ev10 -> fd10q (ev10 and fd10q are gated on A10_T10_DONE via <list>.jsonl.wait).
# Fill lists start only after a self-test: fills_job on v2_test for ac_cal and brace must give exactly the stored
# episode costs. If it fails, no fill list runs (the help job stops; the main job still trains and runs ev10, whose
# eval_job does not use the tap), for a look by hand.
V=$HOME/brace_dgx/v2
export BRACE_ROOT=$V/run PYTHONPATH=$V/code/src BRACE_HEAVY_REGEX="" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export BRACE_PY=$HOME/brace_dgx/work/BRACE/.venv/bin/python
L=$V/run/logs; G=${CUDA_VISIBLE_DEVICES:-0}; ROLE=${ROLE:-main}
say() { echo "$(date "+%F %T") [a10 $ROLE $SLURM_JOB_ID] $*" | tee -a $L/dgx_a10.log; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/brace_mps_a10_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/brace_mps_a10_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && say "MPS daemon on, GPU $G ($(nvidia-smi -L | head -2 | tr '\n' ' ')), host $(hostname), cpus $SLURM_CPUS_PER_TASK"
cd $V/code || exit 1

run() {   # run <name> <per-gpu> <lists...>
  local n=$1 p=$2; shift 2
  for l in "$@"; do
    say "runner $n: list $l start"
    $BRACE_PY -u scripts/run_jobs.py $L/jobs_v2_$l.jsonl --gpus "$G" --per-gpu $p >> $L/dgx_a10_${ROLE}_${n}_$l.out 2>&1
    say "runner $n: list $l done (exit $?)"
  done
}

selftest() {
  local T=/tmp/brace_a10_selftest_$SLURM_JOB_ID      # new folder per job
  BRACE_A10_FILL_DIR=$T $BRACE_PY -u -m brace.exp.job \
    '{"kind": "call", "module": "brace.exp.a10", "fn": "fills_job", "rid": "a10_selftest", "kwargs": {"set_name": "v2_test", "rids": ["ac_cal@qrr_s0", "brace@qrr_s0"], "tag": "selftest"}}' \
    > $L/dgx_a10_selftest_$SLURM_JOB_ID.out 2>&1 || return 1
  $BRACE_PY - "$T" >> $L/dgx_a10_selftest_$SLURM_JOB_ID.out 2>&1 <<'EOF'
import sys, pandas as pd, numpy as np, os
T = sys.argv[1]; ok = True
for r in ("ac_cal@qrr_s0", "brace@qrr_s0"):
    a = pd.read_parquet(f"{T}/v2_test/{r}.parquet"); b = pd.read_parquet(os.path.expanduser(f"~/brace_dgx/v2/run/results/episodes/v2_test/{r}.parquet"))
    same = len(a) == len(b) and np.array_equal(a.is_hs.values, b.is_hs.values) and np.array_equal(a.n_lim.values, b.n_lim.values)
    tot = (a.vol_total - a.Q).abs().max()
    print(r, "identical costs:", same, "| max |filled - Q|:", float(tot), "| mean shares mo/lim/cleanup:",
          [round(float((a[c] / a.vol_total).mean()), 4) for c in ("vol_mo", "vol_lim", "vol_cleanup")])
    ok &= bool(same)
sys.exit(0 if ok else 3)
EOF
}

trained() {   # all five stack@qrr policies exist -> marker for the gated lists
  for s in 0 1 2 3 4; do [ -f $V/run/checkpoints/policies/stack@qrr_s$s.pt ] || return 1; done
  touch $L/A10_T10_DONE
}

if [ "$ROLE" = main ]; then
  ( run A ${PA:-3} t10; trained && say "A10_T10_DONE written" || say "t10 incomplete: marker not written"; run A ${PA:-3} ev10 fd10q ) &
  PA=$!
  if selftest; then
    say "self-test passed (identical costs)"; run B ${PB:-2} fd10
  else
    say "SELF-TEST FAILED (dgx_a10_selftest_$SLURM_JOB_ID.out): no fill list in this job"
  fi
  wait $PA
else
  if selftest; then
    say "self-test passed (identical costs)"; run H ${PH:-2} fd10 ev10 fd10q
  else
    say "SELF-TEST FAILED (dgx_a10_selftest_$SLURM_JOB_ID.out): this job stops"
  fi
fi
echo quit | nvidia-cuda-mps-control
touch $L/A10_DGX_DONE_$SLURM_JOB_ID
say "all lists done"
