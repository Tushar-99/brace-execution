#!/bin/bash
# W2: as soon as the 15 candidates (and TWAP) are complete on the 11 development sets, run the mechanical selection
# (w2_dev.py, PLAN_W2.md) and launch the selected variant V* on U25, sell and buy, 5 seeds, one policy per task:
# on the DGX (qos_full, 24 CPUs; with a TWAP gate against the cluster's output) and, as a fallback, on the cluster.
# The baselines (MMM etc.) keep running; the selection does not use them.
A=/wd/users/s24124/BRACE_v2/review_A13; cd $A || exit 1
PY=/wd/users/s24124/BRACE/.venv/bin/python; D=s24124@dgx-login.iitmandi.ac.in; X=/home/s24124/brace_dgx/x1
L=logs/W2/launch_vstar.log
until $PY - <<'EOF'
import sys
from pathlib import Path
W2, WK = Path("out/W2"), Path("out/W2K")
sets = ["rp_test","rp_oot","rp_heldout_test","rp_heldout_oot","rp_untouched_test","rp_untouched_oot","rp_ho40_test",
        "rp_ho40_oot","rp_iex_test","rp_iex_oot","rp_chix_test","rp_lob12"]
need = []
for s in sets:
    n = ["run:twap@qrr_s0"]
    for rid in ("ppo_snes@qr", "stack@qr"):
        for th in (2, 4, 6): n += [f"trig:{rid}_s{k}:{th}" for k in range(5)]
        n += [f"lim:{rid}_s{k}:1.5" for k in range(5)]
    for th in (2, 4, 6): n += [f"trigaim:ppo_snes@qr_s{k}:{th}" for k in range(5)]
    for tau in ("0.2", "0.5"): n += [f"imbg:ppo_snes@qr_s{k}:{tau}" for k in range(5)]
    need += [W2 / s / f"{x}.parquet" for x in n]
    need += [WK / s / f"run:{rid}_s{k}.parquet" for rid in ("ppo_snes@qr", "stack@qr") for k in range(5)]
miss = [p for p in need if not p.exists()]
print(f"candidates: {len(need) - len(miss)}/{len(need)}", flush=True)
sys.exit(0 if not miss else 1)
EOF
do sleep 90; done >> $L 2>&1
echo "$(date '+%F %T') candidates complete; running selection" >> $L
cd scripts && nice timeout 1800 $PY -u w2_dev.py > ../logs/W2/dev_selection.txt 2>&1; cd ..
SEL=$(grep "^SELECTED:" logs/W2/dev_selection.txt | awk '{print $2}')
echo "$(date '+%F %T') selected: $SEL" >> $L
[ -z "$SEL" ] || [ "$SEL" = "None" ] && { echo "no selection (none eligible or incomplete); stop" >> $L; exit 0; }
# policy names per seed
case "$SEL" in
  kappa_hi:*) rid=${SEL#kappa_hi:}; EXP=W2UK; KAP=22.307110982755333; pol() { echo "run:${rid}_s$1"; } ;;
  *) kind=${SEL%%:*}; rest=${SEL#*:}; rid=${rest%:*}; par=${rest##*:}; EXP=W2U; KAP=""; pol() { echo "$kind:${rid}_s$1:$par"; } ;;
esac
: > tasks/w2/vstar_dgx.txt; : > tasks/w2/vstar_cluster.txt
for side in rp_u25 rp_u25_buy; do for k in 0 1 2 3 4; do
  echo "$X/u25 $EXP $side $(pol $k) --log --spec-json $X/tasks/w2/$side.json --B 4096" >> tasks/w2/vstar_dgx.txt
  echo "$A/roots/u25 $EXP $side $(pol $k) --log --spec-json $A/tasks/w2/$side.json --B 4096" >> tasks/w2/vstar_cluster.txt
done; done
echo "$X/u25 W2UGATE rp_u25 run:twap@qrr_s0 --log --spec-json $X/tasks/w2/rp_u25.json --B 4096" >> tasks/w2/vstar_dgx.txt
echo "$SEL $EXP $KAP" > tasks/w2/vstar_selected.txt
scp -q tasks/w2/vstar_dgx.txt $D:$X/tasks/w2/
DJ=$(timeout 60 ssh -o BatchMode=yes $D "cd $X && sbatch --parsable -p full-b200 --qos=qos_full --gres=gpu:nvidia_b200:1 -c 24 -J w2vstar -o $X/logs/w2pool/vstar_%j.out --export=ALL${KAP:+,W2_KAPPA=$KAP} tasks/w2/w2_dgx_pool.sh $X/tasks/w2/vstar_dgx.txt 11")
echo "$(date '+%F %T') DGX job $DJ" >> $L
XC="$(cat logs/X1/exclude_nodes.txt),n131,n132,n136,n137,n177,n49"
CJ=$(sbatch --parsable -p lowpr -x "$XC" -c 20 -t 12:00:00 -J w2vstarc -o logs/W2/vstar_%j.out \
     --export=ALL,EVAL_SCRIPT=w2_eval.py,POOL_LOGS=$A/logs/W2${KAP:+,W2_KAPPA=$KAP} scripts/run_pool3.sbatch tasks/w2/vstar_cluster.txt 10)
echo "$(date '+%F %T') cluster job $CJ" >> $L
# wait for the DGX job, then gate and sync back (cluster files are never overwritten)
while timeout 60 ssh -o BatchMode=yes $D "squeue -h -j $DJ" 2>/dev/null | grep -q .; do sleep 60; done
echo "$(date '+%F %T') DGX job done: $(timeout 60 ssh -o BatchMode=yes $D "grep -c 'task exit 0' $X/logs/w2pool/vstar_$DJ.out")" >> $L
mkdir -p out/W2UGATE_dgx && rsync -a $D:$X/out/W2UGATE/ out/W2UGATE_dgx/
$PY - >> $L 2>&1 <<'EOF'
import pandas as pd, numpy as np
a = pd.read_parquet("out/W2U/rp_u25/run:twap@qrr_s0.parquet", columns=["is_hs"]).is_hs.to_numpy()
b = pd.read_parquet("out/W2UGATE_dgx/rp_u25/run:twap@qrr_s0.parquet", columns=["is_hs"]).is_hs.to_numpy()
d = float(np.abs(a - b).max()); print(f"DGX gate: TWAP max |cluster - DGX| = {d:.2e} hs -> {'PASS' if d <= 1e-4 else 'FAIL'}")
open("logs/W2/dgx_gate.txt", "w").write(f"{d}\n")
EOF
if awk '{exit !($1 <= 1e-4)}' logs/W2/dgx_gate.txt; then
  for side in rp_u25 rp_u25_buy; do mkdir -p out/$EXP/$side; rsync -a --ignore-existing $D:$X/out/$EXP/$side/ out/$EXP/$side/; done
  echo "$(date '+%F %T') DGX outputs synced (gate passed)" >> $L
else
  echo "$(date '+%F %T') DGX gate FAILED: DGX outputs not used; cluster job $CJ continues" >> $L
fi
ls out/$EXP/rp_u25 out/$EXP/rp_u25_buy >> $L 2>&1
