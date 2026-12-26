#!/bin/bash
# X1: keep the kappa = 6.0 outputs (roots without kappa_range.json) as out/X1_k6 and re-run stages A and C (and their
# clones) at the study's kappa = k_ref = 18.58. Stage B started after kappa_range.json was installed (18.58 already).
set -e
A=/wd/users/s24124/BRACE_v2/review_A13; cd $A
mkdir -p out/X1_k6 logs/pool_x1_k6
for c in rp_fresh rp_fresh_buy rp_fresh_large rp_fresh_buy_large rp_crypto rp_crypto_buy; do
  [ -d out/X1/$c ] && mv out/X1/$c out/X1_k6/$c
done
mv logs/pool/X1_rp_fresh_* logs/pool/X1_rp_crypto* logs/pool_x1_k6/ 2>/dev/null || true
SB="sbatch --parsable -p lowpr -c 12"
: > logs/X1/stageA2_jobs.txt; : > logs/X1/stageC2_jobs.txt
i=0; for n in $ANODES; do f=tasks/x1/A_0$i.txt; [ -f $f ] || break
  $SB -w $n -J x1A$i -o logs/X1/poolA2_${i}_%j.out scripts/run_pool.sbatch $f 6 >> logs/X1/stageA2_jobs.txt; i=$((i+1)); done
i=0; for n in $CNODES; do f=tasks/x1/C_0$i.txt; [ -f $f ] || break
  $SB -w $n -J x1C$i -o logs/X1/poolC2_${i}_%j.out scripts/run_pool.sbatch $f 6 >> logs/X1/stageC2_jobs.txt; i=$((i+1)); done
X=$(cat logs/X1/exclude_nodes.txt)
AJ=$(paste -sd: logs/X1/stageA2_jobs.txt); CJ=$(paste -sd: logs/X1/stageC2_jobs.txt)
for f in tasks/x1/KA_*.txt; do b=$(basename $f .txt)
  $SB -x "$X" -J x1$b -o logs/X1/pool2${b}_%j.out --dependency=afterany:$AJ scripts/run_pool.sbatch $f 6; done > logs/X1/stageKA2_jobs.txt
for f in tasks/x1/KC_*.txt; do b=$(basename $f .txt)
  $SB -x "$X" -J x1$b -o logs/X1/pool2${b}_%j.out --dependency=afterany:$CJ scripts/run_pool.sbatch $f 6; done > logs/X1/stageKC2_jobs.txt
wc -l logs/X1/stageA2_jobs.txt logs/X1/stageC2_jobs.txt logs/X1/stageKA2_jobs.txt logs/X1/stageKC2_jobs.txt
