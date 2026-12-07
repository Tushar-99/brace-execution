#!/bin/bash
# Submit from any directory after w1c_select.py has frozen the validation choice.
set -euo pipefail
V=${BRACE_V3_HOME:-/wd/users/s24124/brace_v3}
cd "$V"
W=$V/roots/w1c
S=code/scripts/v3/v3.sbatch
exec 9>logs/w1c_final_submit.lock
flock 9
read -r arm it < <(python3 - <<'PY'
import json
s = json.load(open("out/W1c/selection.json"))
assert s["arm"] in ("ft", "pr") and s["iteration"] in range(25, 201, 25)
print(s["arm"], s["iteration"])
PY
)
opts=(-p lowpr -x 'n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]' --chdir="$V")
deps=()
for seed in {0..9}; do
  run=w1c_${arm}_s${seed}
  target="$W/checkpoints/policies/${run}_it$it.pt"
  link="trained/links/policies/${run}_it$it.pt"
  if [[ -L "$link" ]]; then
    [[ "$(readlink -m "$link")" == "$(readlink -m "$target")" ]] || { echo "Unexpected policy link $link" >&2; exit 1; }
  elif [[ ! -e "$link" ]]; then
    ln -s "$target" "$link"
  else
    echo "Unexpected regular file $link" >&2; exit 1
  fi
  if [[ ! -s "$target" ]]; then
    (( seed >= 3 )) || { echo "Missing development snapshot $target" >&2; exit 1; }
    active=$(squeue -h -u "$USER" -n "w1cr_${arm}$seed,w1c_${arm}$seed" -o '%i')
    if [[ -z "$active" ]]; then
      active=$(sbatch --parsable "${opts[@]}" -c 4 -t 4-00:00:00 -J "w1c_${arm}$seed" \
        -o "logs/w1c_final_train_${arm}_s${seed}_%j.out" "$S" "$W" train_w1c.py "$arm" "$seed" --iters 200 --stop "$it")
    fi
    while read -r id; do deps+=("${id%%;*}"); done <<< "$active"
  fi
done
dep=()
if (( ${#deps[@]} )); then
  dep=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")")
fi
id=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --array=0-4 -c 4 -t 1-00:00:00 -J w1c_final \
  -o 'logs/w1c_final_%A_%a.out' code/scripts/v3/w1c_final.sbatch)
echo "final array $id arm=$arm iteration=$it" | tee -a logs/w1c_jobs.txt
report=$(sbatch --parsable "${opts[@]}" --dependency="afterok:${id%%;*}" -c 4 -t 01:00:00 -J w1c_report \
  -o 'logs/w1c_report_%j.out' "$S" "$V/roots/fresh_v3" ptests.py t15)
echo "final analysis $report after $id" | tee -a logs/w1c_jobs.txt
