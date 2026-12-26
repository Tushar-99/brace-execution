#!/bin/bash
# Wait for a DGX pool job, copy its X1 outputs back (never overwriting cluster files), then submit the analysis that
# needs them.   dgx_sync_launch.sh DGX_JOBID WHAT     WHAT = h0grid (-> X2 analysis) | crypto (-> X1 crypto part)
A=/wd/users/s24124/BRACE_v2/review_A13; X=/home/s24124/brace_dgx/x1; D=s24124@dgx-login.iitmandi.ac.in
J=$1; WHAT=$2; cd $A
while timeout 60 ssh -o BatchMode=yes $D "squeue -h -j $J" 2>/dev/null | grep -q .; do sleep 60; done
rsync -a --ignore-existing $D:$X/out/X1/ $A/out/X1/ && rsync -a $D:$X/logs/pool/ $A/logs/pool_dgx/ && echo "$(date '+%F %T') synced after DGX job $J"
grep -h "task exit" $(ssh -o BatchMode=yes $D "ls $X/logs/pool_*_$J.out" | sed "s#^#$D:#" | head -0) 2>/dev/null
ssh -o BatchMode=yes $D "grep -h 'task exit' $X/logs/pool_*_$J.out"
XC=$(cat logs/X1/exclude_nodes.txt)
if [ $WHAT = h0grid ]; then
  dep=$(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^(x2p|x1Ah0b|x1A[0-2]$|x1B_)/ {print $1}' | paste -sd:)
  sbatch --parsable -p lowpr -x "$XC" -c 2 -J x2ana -o logs/ana/x2_%j.out ${dep:+--dependency=afterany:$dep} scripts/py.sbatch x2_analyze.py 10000
else
  dep=$(squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^(x1C|x1K_rp_crypto|x1K1cr)/ {print $1}' | paste -sd:)
  sbatch --parsable -p lowpr -x "$XC" -c 2 -J x1a_crypto -o logs/ana/x1_crypto_%j.out ${dep:+--dependency=afterany:$dep} scripts/py.sbatch x1_analyze.py 10000 X1 rp_crypto,rp_crypto_buy crypto
fi
echo "$(date '+%F %T') launched analysis for $WHAT"
