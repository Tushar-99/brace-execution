#!/bin/bash
# Copy v3 DGX policies to the cluster (never overwriting), mirroring each DGX root's checkpoints so that every policy
# keeps its own prior: trained/w6/checkpoints (W6 prior) and trained/main/checkpoints (v2 prior). The evaluation dir
# trained/links/policies holds symlinks; brace.exp.common.load_policy then takes the prior from the link target's root.
D=s24124@dgx-login.iitmandi.ac.in; T=/wd/users/s24124/brace_v3/trained
mkdir -p $T/w6/checkpoints/policies $T/main/checkpoints/policies $T/links/policies
rsync -a --ignore-existing $D:brace_dgx/v3/root_w6/checkpoints/prior.pt $T/w6/checkpoints/
rsync -a --ignore-existing $D:brace_dgx/v3/root_w6/checkpoints/policies/ $T/w6/checkpoints/policies/
rsync -a --ignore-existing $D:brace_dgx/v3/root_main/checkpoints/policies/ $T/main/checkpoints/policies/
ln -sfn /wd/users/s24124/BRACE_v2/full_implementation/checkpoints/prior.pt $T/main/checkpoints/prior.pt
rsync -a $D:brace_dgx/v3/root_w6/results/runs/ $T/w6/runs/ 2>/dev/null; rsync -a $D:brace_dgx/v3/root_main/results/runs/ $T/main/runs/ 2>/dev/null
for r in w6 main; do for f in $T/$r/checkpoints/policies/*.pt; do ln -sfn $f $T/links/policies/$(basename $f); done; done
ls $T/links/policies | wc -l
