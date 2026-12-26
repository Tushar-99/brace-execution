#!/bin/bash
# A13: submit the CPU replay jobs of E1 (frontier), E2 (logged runs + clones) and E4 (impact / deep book).
#   bash submit_replay.sh E1|E2|E4 [SET ...]      (default: the 12 replay component sets)
A=/wd/users/s24124/BRACE_v2/review_A13
F=/wd/users/s24124/BRACE_v2/full_implementation
cd $A || exit 1
EXP=$1; shift
SETS=${*:-"rp_test rp_oot rp_heldout_test rp_heldout_oot rp_untouched_test rp_untouched_oot rp_ho40_test rp_ho40_oot rp_iex_test rp_iex_oot rp_chix_test rp_lob12"}
SB="sbatch --parsable -p lowpr,week -x n[36,66,74-79,84]"
mkdir -p logs/$EXP
seeds() { local m=$1 lo=$2 hi=$3 s out=""; for s in $(seq $lo $hi); do out="$out,run:$m""_s$s"; done; echo "${out#,}"; }
clones() { local m=$1 lo=$2 hi=$3 s out=""; for s in $(seq $lo $hi); do out="$out,cloneG:$m""_s$s,cloneA:$m""_s$s"; done; echo "${out#,}"; }
G="run:twap@qrr_s0"
for set in $SETS; do
  case $EXP in
  E1)
    L1="$G,run:ac_cal@qrr_s0,run:a9_kl@qrr_s0,run:a9_amb@qrr_s0,run:ac_lo@qrr_s0"
    for k in 0.01 0.5 1 2 3 4 6 8 12 16 24 32; do L1="$L1,ac:$k"; done
    L2="$G"; for k in 0.01 0.5 1 2 3 4 6 8 12 16 24 32; do L2="$L2,aclo:$k"; done
    L3="$G"; for k in 0.01 0.5 1 2 3 4 6 8 12 16 24 32; do L3="$L3,acc:$k"; done; for k in 4 5 6 7 8 9 10; do L3="$L3,ctwap:$k"; done
    i=0; for L in "$L1" "$L2" "$L3"; do i=$((i+1))
      $SB -J a13e1_$set -o logs/E1/${set}_c${i}_%j.out scripts/run_eval.sbatch $F E1 $set "$L" --gate; done ;;
  E2)
    declare -A J
    J[l1]=$($SB -J a13l_$set -o logs/E2/${set}_l1_%j.out scripts/run_eval.sbatch $F E2 $set "$(seeds stack@qr 0 4)" --log --gate)
    J[l2]=$($SB -J a13l_$set -o logs/E2/${set}_l2_%j.out scripts/run_eval.sbatch $F E2 $set "$(seeds stack@qr 5 9)" --log --gate)
    J[l3]=$($SB -J a13l_$set -o logs/E2/${set}_l3_%j.out scripts/run_eval.sbatch $F E2 $set "$(seeds ppo_snes@qr 0 4)" --log --gate)
    J[l4]=$($SB -J a13l_$set -o logs/E2/${set}_l4_%j.out scripts/run_eval.sbatch $F E2 $set "$(seeds brace@qrr 0 4)" --log --gate)
    J[l5]=$($SB -J a13l_$set -o logs/E2/${set}_l5_%j.out scripts/run_eval.sbatch $F E2 $set "$(seeds stack@qrr 0 4)" --log --gate)
    $SB -J a13l_$set -o logs/E2/${set}_l6_%j.out scripts/run_eval.sbatch $F E2 $set \
      "$(seeds mopo@qrr 0 4),run:ppo_dr@qrr_s0,run:ppo_mv@qrr_s0,$G,run:ac_cal@qrr_s0,run:a9_kl@qrr_s0" --log --gate >/dev/null
    $SB -J a13k_$set -o logs/E2/${set}_k1_%j.out --dependency=afterok:${J[l1]} scripts/run_eval.sbatch $F E2 $set "$(clones stack@qr 0 4)" >/dev/null
    $SB -J a13k_$set -o logs/E2/${set}_k2_%j.out --dependency=afterok:${J[l2]} scripts/run_eval.sbatch $F E2 $set "$(clones stack@qr 5 9)" >/dev/null
    $SB -J a13k_$set -o logs/E2/${set}_k3_%j.out --dependency=afterok:${J[l3]} scripts/run_eval.sbatch $F E2 $set "$(clones ppo_snes@qr 0 4)" >/dev/null
    $SB -J a13k_$set -o logs/E2/${set}_k4_%j.out --dependency=afterok:${J[l4]} scripts/run_eval.sbatch $F E2 $set "$(clones brace@qrr 0 4)" >/dev/null
    $SB -J a13k_$set -o logs/E2/${set}_k5_%j.out --dependency=afterok:${J[l5]} scripts/run_eval.sbatch $F E2 $set "$(clones stack@qrr 0 4)" >/dev/null ;;
  E4)
    S4="$G,run:ac_cal@qrr_s0,run:a9_kl@qrr_s0"; for k in 0.01 1 2 4 8 32; do S4="$S4,ac:$k"; done; for k in 4 6 8; do S4="$S4,ctwap:$k"; done
    S4="$S4,$(seeds stack@qr 0 9)"
    N4="$(seeds ppo_snes@qr 0 4),$(seeds brace@qrr 0 4)"
    for h in 0 60 inf; do
      $SB -J a13i_$set -o logs/E4/${set}_h${h}_a_%j.out scripts/run_eval.sbatch $F E4 $set "$S4" --half-life $h >/dev/null
      $SB -J a13i_$set -o logs/E4/${set}_h${h}_b_%j.out scripts/run_eval.sbatch $F E4 $set "$N4" --half-life $h >/dev/null
    done ;;
  esac
done
squeue -u $USER -h | wc -l
