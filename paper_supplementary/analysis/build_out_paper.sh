#!/bin/bash
# Results tree the papers are built from: out/ as before, except the fresh-day analyses that involve learned policies,
# which come from the re-run at the registered kappa = k_ref = 18.58 (out_k18/). Also X1/X2 (extension) results.
A=/wd/users/s24124/BRACE_v2/review_A13; P=$A/out_paper; rm -rf $P; mkdir -p $P
for f in $A/out/*.json; do ln -s $f $P/$(basename $f); done
for f in E5 F1 F3 F15 F3ACC F3H0; do
  [ -s $A/out_k18/${f}_results.json ] || { echo "MISSING out_k18/${f}_results.json"; exit 1; }
  rm -f $P/${f}_results.json; ln -s $A/out_k18/${f}_results.json $P/${f}_results.json; done
ln -s $A/out_k18/E5 $P/E5; ln -s $A/out_k18/F15 $P/F15; ln -s $A/out_k18/F1 $P/F1; ln -s $A/out_k18/F3 $P/F3
for d in E1 E2 E4 S7 SIM F3ACC; do [ -e $A/out/$d ] && [ ! -e $P/$d ] && ln -s $A/out/$d $P/$d; done
echo "out_paper built: $(ls $P | wc -l) entries"; ls -la $P | grep -E "E5|F1_|F3_|F15|F3ACC|F3H0|X1_results|X2_results"
