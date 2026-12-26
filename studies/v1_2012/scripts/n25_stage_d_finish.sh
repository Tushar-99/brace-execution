#!/bin/bash
# Stage D finisher (configs/n25_search.yaml, stage_d). Launched once by keepalive_hook.sh after the DGX evaluation job
# writes ~/brace_dgx/STAGE_D_DONE_E (or by hand). Steps, each logged to $D/finish.log:
#   1. fetch stage_d_results.tar.gz (+ stage_d.log) from the DGX into $D = /wd/users/s24124/BRACE_N25_P2D and unpack it
#      (BRACE_N25_P2 with the part-2 results stays untouched);
#   2. re-run the registered analysis (brace.exp.n25_search) on the cluster from the fetched episode files in a separate
#      check root and compare every number with the DGX's own analysis (report/analysis_rerun_check.txt);
#   3. run the independent checker scripts/n25_verify.py on $D (report/verification_report.md; the DGX's copy is kept as
#      verification_report_dgx.md);
#   4. back up the stage A-C report (BRACE_N25/report -> BRACE_N25/report_stageABC, once) and regenerate the merged
#      report BRACE_N25/report/RESULTS.md (part 1 + part 2 stages A-D) with scripts/n25_report.py.
# A lock directory makes it run once; a failed step removes the lock so the hook retries (at most 3 failures).
B=/wd/users/s24124/BRACE; R=${FIN_R:-/wd/users/s24124/BRACE_N25}; D=${FIN_D:-/wd/users/s24124/BRACE_N25_P2D}
TAR=${FIN_TAR:-brace_dgx/work/stage_d_results.tar.gz}; DLOG=${FIN_LOG:-brace_dgx/work/stage_d.log}   # overrides for a test run
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; DX=s24124@dgx-login.iitmandi.ac.in
PY=$B/.venv/bin/python
mkdir -p $D
mkdir $D/.lock 2>/dev/null || exit 0
exec >> $D/finish.log 2>&1
say() { echo "$(date '+%F %T') $*"; echo "$(date '+%F %T') stage-D finish: $*" >> $R/logs/hook_resubmits.log; }
fail() { say "FAILED: $*"; rmdir $D/.lock; exit 1; }
say "start on $(hostname -s)"
cd $B || fail "no $B"
export PYTHONPATH=src
# 1. fetch and unpack
rsync -a -e "$SSH" $DX:$TAR $DX:$DLOG $D/ || fail "rsync"
$SSH $DX 'cat ~/brace_dgx/logs_slurm/n25-stageD-e_*.out' > $D/dgx_job_stage_d.out 2>/dev/null < /dev/null
tar -tzf $D/$(basename $TAR) > /dev/null || fail "archive is corrupt"
tar -xzf $D/$(basename $TAR) -C $D || fail "unpack"
rsync -a -e "$SSH" $DX:brace_dgx/work/BRACE_N25/logs/stage_d_runner_3.out $D/logs/ 2>/dev/null   # extra evd runner (10:31)
[ -e $D/results/prior ] || ln -s $R/results/prior $D/results/prior
mkdir -p $D/configs && cp -p $R/configs/base.yaml $R/configs/n25_search.yaml $D/configs/
[ -f $D/report/verification_report.md ] && cp -p $D/report/verification_report.md $D/report/verification_report_dgx.md
date '+%F %T' > $D/FETCHED
say "fetched $(du -h $D/$(basename $TAR) | cut -f1) archive, $(ls $D/results/episodes | wc -l) episode files"
# 2. re-run the analysis on the cluster and compare with the DGX's
C=$D/cluster_check; mkdir -p $C/results $C/configs
ln -sfn $D/results/episodes $C/results/episodes; ln -sfn $R/results/prior $C/results/prior
cp -p $R/configs/base.yaml $R/configs/n25_search.yaml $C/configs/
line=$(BRACE_ROOT=$C $PY -m brace.exp.n25_search 2>&1 | grep -v Warning | tail -1)
say "cluster analysis: $line"
$PY - $D/results/n25_search $C/results/n25_search > $D/report/analysis_rerun_check.txt 2>&1 <<'EOF'
import json, math, sys, filecmp
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
diffs = []
def cmp(x, y, p):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y: diffs.append(f"{p}/{k}: only in {'DGX' if k in x else 'cluster'}")
            else: cmp(x[k], y[k], f"{p}/{k}")
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): diffs.append(f"{p}: length {len(x)} vs {len(y)}")
        for i, (u, v) in enumerate(zip(x, y)): cmp(u, v, f"{p}[{i}]")
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if not (x == y or (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-9 * max(1.0, abs(x))):
            diffs.append(f"{p}: {x} vs {y}")
    elif x != y: diffs.append(f"{p}: {x!r} vs {y!r}")
cmp(json.load(open(a / "summary.json")), json.load(open(b / "summary.json")), "summary")
for f in sorted(p.name for p in a.glob("*.csv")):
    if not (b / f).exists() or not filecmp.cmp(a / f, b / f, shallow=False): diffs.append(f"{f}: differs")
print(f"analysis re-run on the cluster vs the DGX's analysis: {len(diffs)} differences")
print("\n".join(diffs[:200]))
EOF
say "$(head -1 $D/report/analysis_rerun_check.txt)"
# 3. independent checker
$PY scripts/n25_verify.py $D > $D/report/verify_stdout.txt 2>&1; vrc=$?
say "verification (exit $vrc): $(tail -1 $D/report/verify_stdout.txt)"
# 4. merged report
[ -d $R/report_stageABC ] || cp -a $R/report $R/report_stageABC
$PY scripts/n25_report.py $R $D > $D/report/report_stdout.txt 2>&1 || fail "report: $(grep -v Warning $D/report/report_stdout.txt | tail -1)"
say "report: $(grep -v Warning $D/report/report_stdout.txt | tail -1)"
ls $R/report/figures/ | grep -q stage_d || say "WARNING: no stage-D figure in $R/report/figures"
date '+%F %T' > $D/FINISHED
say "done; merged report $R/report/RESULTS.md (stage A-C report kept in $R/report_stageABC)"
