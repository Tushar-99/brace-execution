#!/bin/bash
#SBATCH -c 2
#SBATCH -t 1-00:00:00
#SBATCH -o /wd/users/s24124/BRACE_v2/full_implementation/logs/a11_data_%A_%a.out
# Amendment A11: events + meta of one stock of one dataset (the main study's data step, scripts/v2_data_one.py,
# with BRACE_ROOT = that dataset's root). One stock per array task, in the order of the root's data.assets.
#   sbatch -J a11-data-iex -p lowpr,week -x "n[36,66,74-79,84,91,105]" --array=0-15 --export=ALL,DS=iex scripts/a11_data.sbatch
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation
R=/wd/users/s24124/BRACE_A11/$DS
PY=/wd/users/s24124/BRACE/.venv/bin/python
cd $F || exit 1
tk=$($PY -c "import yaml; print(yaml.safe_load(open('$R/configs/base.yaml'))['data']['assets'][$SLURM_ARRAY_TASK_ID])")
echo "$(date '+%F %T') A11 data $DS $tk on $(hostname) ($(free -g | awk '/Mem/{print $7}') GB available)"
BRACE_ROOT=$R $PY -I -u scripts/v2_data_one.py $tk 2>&1 | grep --line-buffered -v Warning || exit 1
