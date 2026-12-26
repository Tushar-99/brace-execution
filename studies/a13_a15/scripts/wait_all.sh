#!/bin/bash
# Light watcher: returns when every analysis job (K18, X1 parts, crypto, X2) has finished and both DGX syncs launched.
A=/wd/users/s24124/BRACE_v2/review_A13
until grep -q "launched analysis" $A/logs/ana/sync_h0grid.log 2>/dev/null && grep -q "launched analysis" $A/logs/ana/sync_crypto.log 2>/dev/null \
      && ! squeue -u $USER -h -o "%j" | grep -qE "^(k18a_|x1a_|x2ana)"; do sleep 60; done
date; ls -la $A/out_k18/*_results.json $A/out/X1_parts/ $A/out/X2_results.json 2>&1 | tail -15
