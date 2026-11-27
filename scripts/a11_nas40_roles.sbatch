#!/bin/bash
#SBATCH -J a11-nas40-roles
#SBATCH -c 8
#SBATCH -t 0-06:00:00
#SBATCH -o /wd/users/s24124/BRACE_A11/nas40/logs/roles_%j.out
# Amendment A11, dataset nas40, after the 12 book rebuilds (scripts/a11_itch_convert.sh): data-atlas statistics of the
# training and validation days (visible executions per day, median quoted spread in ticks), then the final config with
# the stock roles (scripts/a11_make_config.py nas40). Marker logs/A11_NAS40_CONFIG_DONE (read by scripts/a11_watch.sh).
set -o pipefail
F=/wd/users/s24124/BRACE_v2/full_implementation; R=/wd/users/s24124/BRACE_A11/nas40; T=/wd/users/s24124/BRACE/tools
PY=/wd/users/s24124/BRACE/.venv/bin/python
DAYS="2019-01-30 2019-03-27 2019-05-30 2019-07-30 2019-08-30 2019-10-18 2019-10-30 2019-12-30 2020-01-30 2021-07-13 2021-08-13 2025-11-28"
for d in $DAYS; do [ -f $R/data/lobster/_done_$d ] || { echo "book rebuild of $d missing"; exit 1; }; done
B=$R/data/atlas_train_books; mkdir -p $B
for d in $DAYS; do for f in $R/data/lobster/*_${d}_lob10.npz; do [ -e $B/$(basename $f) ] || ln -s $f $B/$(basename $f); done; done
echo "$(date '+%F %T') atlas over $(ls $B | wc -l) books on $(hostname)"
$PY -I $T/data_atlas.py $R/data/atlas_train.jsonl nasdaq=$B --workers 8 || exit 1
$PY -I $T/atlas_merge.py $R/data/atlas_train.csv $R/data/atlas_train.jsonl || exit 1
cd $F && $PY -I scripts/a11_make_config.py nas40 || exit 1
touch $R/logs/A11_NAS40_CONFIG_DONE
echo "$(date '+%F %T') A11_NAS40_CONFIG_DONE"
