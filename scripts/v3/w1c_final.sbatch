#!/bin/bash
# One independent final replay condition per array task. All ten selected policies
# share the same windows and the discarded warm-up within that condition.
set -euo pipefail
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
cd "$V"
S=code/scripts/v3/v3.sbatch
SF=/wd/users/s24124/BRACE_v2/review_A13/tasks/rp_fresh_spec.json
R="$V/roots/fresh_v3"
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) h=0;; 1) h=10;; 2) h=60;; 3) h=inf;; 4) h=registered;;
  *) exit 2;;
esac
exec 9>"logs/w1c_final_$h.lock"
flock 9
# Registered selection must already exist; evaluation tasks never write it.
policies=$(python3 - "$h" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path("out/W1c/selection.json").read_text())
arm, it = s["arm"], s["iteration"]
if arm not in ("pr", "ft") or it not in range(25, 201, 25):
    raise ValueError("Invalid W1c selection")
names = [f"w1c_{arm}_s{i}_it{it}" for i in range(10)]
for name in names:
    if not Path(f"trained/links/policies/{name}.pt").is_file():
        raise FileNotFoundError(name)
policies = ["trun:" + n for n in names]
if sys.argv[1] != "registered":
    policies.append(s["ac_val"]["policy"])
print(",".join(policies))
PY
)
if [[ "$h" == registered ]]; then
  bash "$S" "$R" eval_reg.py W1c rp_fresh "$policies" --spec-json "$SF" --B 4096
else
  bash "$S" "$R" eval_deep.py W1 "$SF" "$policies" --half-life "$h" --B 4096 \
    --deepwin "$V/roots/fresh_deep/deepwin_rp_fresh_4096.npz"
fi
