#!/bin/bash
#SBATCH -J a11_itch
#SBATCH -N 1
#SBATCH -c 6
#SBATCH -t 0-08:00:00
#SBATCH -o /wd/users/s24124/BRACE_A11/nas40/logs/itch_%x_%j.out
# Amendment A11 (configs/v2_prereg.yaml), dataset nas40: the A9a book rebuild (same tools, same steps) of the forty
# stocks (configs/base.yaml v2_markets.ho40) for ONE training or validation day of the main study, from the raw
# Nasdaq ITCH file (read only), with the study's tools (../../BRACE/tools: itch_filter, itch_to_lobster.py;
# unchanged), 4 symbol groups rebuilt in parallel. Output /wd/users/s24124/BRACE_A11/nas40/data/lobster/<SYM>_<date>_lob10.npz
#   sbatch -p lowpr,week -x "n[36,66,74-79,84,91,105]" -J a11_itch_2019-01-30 scripts/a11_itch_convert.sh 01302019.NASDAQ_ITCH50.gz 2019-01-30
F=/wd/users/s24124/BRACE_v2/full_implementation; T=/wd/users/s24124/BRACE/tools; RAW=/wd/users/s24124/BRACE/data/itch/raw
PY=/wd/users/s24124/BRACE/.venv/bin/python
f=$1; d=$2; O=/wd/users/s24124/BRACE_A11/nas40/data/lobster; W=/wd/users/s24124/BRACE_A11/nas40/data/tmp_$d
mkdir -p $O $W; cd $F || exit 1
[ -f $O/_done_$d ] && { echo "skip $d"; exit 0; }
SYMS=$($PY -c "import yaml; print(' '.join(yaml.safe_load(open('configs/base.yaml'))['v2_markets']['ho40']))")
echo "a9 itch $d $(hostname) $(date '+%F %T'): $(echo $SYMS | wc -w) symbols"
zcat $RAW/$f | $T/itch_filter $SYMS > $W/all.bin 2> $O/filter_$d.log || { echo "filter FAILED"; exit 1; }
echo "$(date +%T) filtered: $(tail -n +1 $O/filter_$d.log | grep -c SYMBOL) symbols found, $(stat -c %s $W/all.bin) bytes"
# split by symbol group (records keep the converter's layout; symbol index renumbered within each group)
$PY - "$W" $SYMS <<'PY'
import sys, numpy as np
w, syms = sys.argv[1], sys.argv[2:]
REC = np.dtype([("type", "u1"), ("side", "u1"), ("sym", "<u2"), ("shares", "<u4"), ("ts", "<u8"), ("ref", "<u8"),
                ("ref2", "<u8"), ("price", "<u4"), ("flag", "u1"), ("pad", "u1", 3)])
r = np.fromfile(f"{w}/all.bin", dtype=REC)
G = 4
for g in range(G):
    idx = list(range(g, len(syms), G))
    m = np.isin(r["sym"], idx)
    x = r[m].copy()
    remap = np.zeros(len(syms), dtype=np.uint16); remap[idx] = np.arange(len(idx))
    x["sym"] = remap[x["sym"]]
    x.tofile(f"{w}/g{g}.bin")
    open(f"{w}/g{g}.syms", "w").write(" ".join(syms[i] for i in idx))
    print(f"group {g}: {len(idx)} symbols, {m.sum()} records", flush=True)
PY
: > $W/all.bin      # emptied, not removed (no rm on a variable path)
ok=0
for g in 0 1 2 3; do
  ( $PY $T/itch_to_lobster.py $W/g$g.bin $d $O $(cat $W/g$g.syms) > $O/rebuild_${d}_g$g.log 2>&1 && echo ok > $W/g$g.ok ) &
done
wait
for g in 0 1 2 3; do [ -f $W/g$g.ok ] && ok=$((ok + 1)); done
echo "$(date +%T) rebuilt groups ok: $ok / 4; rows lines: $(cat $O/rebuild_${d}_g*.log | grep -c rows)"
if [ $ok = 4 ]; then for g in 0 1 2 3; do : > $W/g$g.bin; done; touch $O/_done_$d; echo "DONE $d"; else echo "FAILED $d (see rebuild logs)"; exit 1; fi
