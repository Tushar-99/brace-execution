#!/bin/bash
# K18: re-run of the registered fresh-day evaluations (E5, F1, F3, F15) with the study's kappa = k_ref = 18.58
# (PLAN.md: "at kappa = k_ref"). The original fresh runs used kappa = 6.0 because roots/fresh had no
# results/prior/kappa_range.json (kappa_range() default). Schedules ignore kappa: their files are linked, and TWAP is
# re-run as a check. Output tree out_k18/ (A13_OUT), same layout as out/, so the A13/A14 analysis code reads it.
A=/wd/users/s24124/BRACE_v2/review_A13; O=$A/out; K=$A/out_k18; T=$A/tasks/k18; FR=$A/roots/fresh
mkdir -p $T $K/E5/rp_fresh $K/F1/rp_fresh/h0 $K/F15 $K/F3
for d in rp_fresh2 rp_fresh3 rp_fresh4; do mkdir -p $K/F3/$d; done
for d in rp_fresh rp_fresh2 rp_fresh3 rp_fresh4; do mkdir -p $K/F15/$d; done
lnk() { for f in "$1"/$2; do [ -e "$f" ] && ln -sfn "$f" "$3/$(basename "$f")"; done; }
lnk $O/E5/rp_fresh 'ac:*.parquet' $K/E5/rp_fresh; lnk $O/E5/rp_fresh 'ctwap:*.parquet' $K/E5/rp_fresh
lnk $O/E5/rp_fresh 'run:ac_cal@qrr_s0.parquet' $K/E5/rp_fresh; lnk $O/E5/rp_fresh 'run:a9_kl@qrr_s0.parquet' $K/E5/rp_fresh
lnk $O/F1/rp_fresh/h0 'ac:*.parquet' $K/F1/rp_fresh/h0; lnk $O/F1/rp_fresh/h0 'ctwap:*.parquet' $K/F1/rp_fresh/h0
lnk $O/F1/rp_fresh/h0 'run:ac_cal@qrr_s0.parquet' $K/F1/rp_fresh/h0; lnk $O/F1/rp_fresh/h0 'run:a9_kl@qrr_s0.parquet' $K/F1/rp_fresh/h0
lnk $O/F1/rp_fresh/h0 'deep_*.json' $K/F1/rp_fresh/h0
for d in rp_fresh2 rp_fresh3 rp_fresh4; do lnk $O/F3/$d 'run:twap@qrr_s0.parquet' $K/F3/$d; done
sp() { echo "--spec-json $A/tasks/${1}_spec.json --B 4096"; }
s() { local m=$1 a=$2 b=$3 o="" i; for i in $(seq $a $b); do o="$o,$4$m""_s$i"; done; echo "${o#,}"; }
{
echo "$FR E5 rp_fresh $(s stack@qr 0 4 run:) --log $(sp rp_fresh)"
echo "$FR E5 rp_fresh $(s stack@qr 5 9 run:) --log $(sp rp_fresh)"
echo "$FR E5 rp_fresh $(s ppo_snes@qr 0 4 run:) --log $(sp rp_fresh)"
echo "$FR E5 rp_fresh $(s brace@qrr 0 4 run:),run:twap@qrr_s0 --log $(sp rp_fresh)"
for d in rp_fresh2 rp_fresh3 rp_fresh4; do echo "$FR F3 $d $(s ppo_snes@qr 0 4 run:) --log $(sp $d)"; done
for d in rp_fresh rp_fresh2 rp_fresh3 rp_fresh4; do
  echo "$FR F15 $d $(s brace@qrr 0 4 run:) $(sp $d)"; echo "$FR F15 $d $(s stack@qrr 0 4 run:) $(sp $d)"; done
echo "$FR F1 rp_fresh $(s stack@qr 0 4 run:),run:twap@qrr_s0 --half-life 0 $(sp rp_fresh)"
echo "$FR F1 rp_fresh $(s stack@qr 5 9 run:) --half-life 0 $(sp rp_fresh)"
echo "$FR F1 rp_fresh $(s ppo_snes@qr 0 4 run:) --half-life 0 $(sp rp_fresh)"
echo "$FR F1 rp_fresh $(s brace@qrr 0 4 run:) --half-life 0 $(sp rp_fresh)"
} > $T/runs.txt
{
sed "s#^#X#" /dev/null
grep -h "" $A/tasks/a14_f3.txt
for d in rp_fresh2 rp_fresh3 rp_fresh4; do echo "$FR F3 $d $(s ppo_snes@qr 0 4 cloneG:) --clone-src F3 $(sp $d)"; done
} > $T/clones.txt
split -l 6 -d --additional-suffix=.txt $T/runs.txt $T/runs_; split -l 5 -d --additional-suffix=.txt $T/clones.txt $T/clones_
wc -l $T/*.txt
