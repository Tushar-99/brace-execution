"""Watchdog for the follow-up study (configs/followup_prereg.yaml).

Runs until the follow-up finishes. Every 2 min it checks for anything that needs a person; it writes a status
line to logs/fu_watchdog.log every 10 min, and exits (printing the problem) as soon as one of these appears:
  - a failed job (ERR in a worker log, or a new results/runs/failed record of a follow-up job)
  - a worker that stopped before finishing (SLURM state, or a Traceback in the worker log)
  - no job finished for STALL_MIN minutes
  - a follow-up output with non-finite or implausible numbers, or incomplete episodes
  - a reproducibility check that fails (follow-up reruns of main-study runs that should match)
  - a GPU in use that is overheating or throttled, or low disk space
Already-reported issues are stored in logs/fu_watchdog_state.json, so a restart reports only new ones.
Exit 0 with ALL_DONE when every follow-up list is finished.

python scripts/fu_watchdog.py 150577 150578 150579
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_jobs import job_rid                     # noqa: E402
from brace.utils.common import run_done          # noqa: E402

STALL_MIN = 45
LOG = ROOT / "logs" / "fu_watchdog.log"
STATE = ROOT / "logs" / "fu_watchdog_state.json"
WORKERS = sys.argv[1:]
LISTS = {n: [json.loads(l) for l in open(ROOT / "logs" / f"jobs_fu_{n}.jsonl")] for n in ("train", "a", "b")}
FU_RIDS = {job_rid(j) for J in LISTS.values() for j in J}
state = json.loads(STATE.read_text()) if STATE.exists() else {"reported": [], "checked": []}
reported, checked = set(state["reported"]), set(state["checked"])


def save():
    STATE.write_text(json.dumps({"reported": sorted(reported), "checked": sorted(checked)}))


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def sh(cmd, timeout=30):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def wlog(w):
    p = ROOT / "logs" / f"slurm_fu_{w}.out"
    return p.read_text(errors="replace") if p.exists() else ""


def progress():
    out = {}
    for n, J in LISTS.items():
        out[n] = (sum(run_done("train" if j["kind"] == "train" else "calls", job_rid(j)) for j in J), len(J))
    return out


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def check_outputs(issues):
    import pandas as pd
    for p in sorted((ROOT / "results" / "followup").glob("e*/*.json")):
        if str(p) in checked:
            continue
        try:
            j = json.loads(p.read_text())
        except Exception:
            continue                                   # being written
        h = j.get("harm_hs", j.get("harm_mean_hs"))
        if not finite(h) or abs(h) > 100:
            issues.append(f"implausible harm {h} in {p.relative_to(ROOT)}")
        checked.add(str(p))
        # reproducibility: follow-up reruns of main-study cells
        if p.parent.name == "e03" and p.stem.endswith("_s0"):
            o = ROOT / "results" / "e03" / p.name
            if o.exists():
                h0 = json.loads(o.read_text())["harm_mean_hs"]
                if abs(h - h0) > 0.05:
                    issues.append(f"adversary rerun differs from main study: {p.stem} {h:.3f} vs {h0:.3f} hs (same GPU model)")
        if p.parent.name == "e13" and "_s0_a0" in p.stem:
            o = ROOT / "results" / "e13" / (p.stem.replace("_a0", "") + ".json")
            if o.exists():
                h0 = json.loads(o.read_text())["harm_hs"]
                if abs(h - h0) > 0.5:
                    issues.append(f"attack rerun differs from main study: {p.stem} {h:.3f} vs {h0:.3f} hs (GP100 vs 1080 Ti)")
    for d in sorted((ROOT / "results" / "episodes").glob("fu*")):
        for f in sorted(d.glob("*.parquet")):
            if str(f) in checked:
                continue
            try:
                x = pd.read_parquet(f, columns=["is_hs", "completed"])
            except Exception:
                continue
            bad = (~x.is_hs.map(lambda v: math.isfinite(v))).sum()
            if bad or x.is_hs.abs().max() > 1000 or x.completed.mean() < 0.99:
                issues.append(f"suspicious episodes in {f.relative_to(ROOT)}: {bad} non-finite, max |hs| "
                              f"{x.is_hs.abs().max():.1f}, completed {x.completed.mean():.3f}")
            checked.add(str(f))
    for f in sorted((ROOT / "results" / "episodes" / "e7_fixed").glob("*_trace.npz")):
        if str(f) in checked:
            continue
        import numpy as np
        try:
            o = np.load(f)["oracle"]
        except Exception:
            continue
        z = float((o.sum(-1) < 1e-6).mean())
        if z > 0:
            issues.append(f"corrected filter still has all-zero beliefs ({z:.3%}) in {f.name}")
        checked.add(str(f))


def check_gpus(issues):
    nodes = sh("squeue -u $USER -h -t R -n brace_fu -o %N").split()
    q = ("nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,utilization.gpu --format=csv,noheader,nounits"
         " | sed \"s/^/$(hostname -s),/\"")
    cmd = " ".join(f"ssh -o BatchMode=yes -o ConnectTimeout=5 -o GSSAPIAuthentication=no {n} '{q}' &"
                   for n in sorted(set(nodes))) + " wait"
    for line in sh(cmd, timeout=60).strip().splitlines():
        try:
            n, i, t, c, u = [v.strip() for v in line.split(",")]
            i, t, c, u = int(i), int(t), int(c), int(u)
        except ValueError:
            continue
        if u > 50 and (t >= 88 or c < 500):
            issues.append(f"GPU {n}:{i} in use but overheating or throttled: {t} C, {c} MHz, {u} %")


def main():
    t0 = time.time()
    last_ok_n = sum(len(re.findall(r" OK ", wlog(w))) for w in WORKERS)
    last_ok_t = time.time()
    last_status = 0
    log(f"watchdog start, workers {' '.join(WORKERS)}")
    while True:
        issues = []
        logs = {w: wlog(w) for w in WORKERS}
        for w, s in logs.items():
            for l in s.splitlines():
                if " ERR " in l:
                    issues.append(f"job failed ({w}): {l.strip()}")
            if "Traceback" in s:
                issues.append(f"worker {w} log has a Traceback")
        st = {l.split()[0]: l.split()[1] for l in sh("squeue -u $USER -h -o '%i %T'").splitlines() if l.strip()}
        for w in WORKERS:
            if st.get(w) != "RUNNING" and "FU_B_DONE" not in logs[w]:
                acct = sh(f"sacct -j {w} -n -X -o State,ExitCode").strip()
                issues.append(f"worker {w} is not running ({st.get(w) or acct or 'gone'}) and has not finished")
        fdir = ROOT / "results" / "runs" / "failed"
        for f in (fdir.glob("*.json") if fdir.exists() else []):
            if f.stat().st_mtime > t0 - 3600 * 3 and f.stem in FU_RIDS:
                issues.append(f"failed-run record {f.name}")
        n_ok = sum(len(re.findall(r" OK ", s)) for s in logs.values())
        if n_ok > last_ok_n:
            last_ok_n, last_ok_t = n_ok, time.time()
        elif time.time() - last_ok_t > STALL_MIN * 60:
            issues.append(f"no job finished for {STALL_MIN} min (last at {time.strftime('%T', time.localtime(last_ok_t))})")
            last_ok_t = time.time()
        try:
            check_outputs(issues)
        except Exception as e:                        # a check that breaks must not stop the watch
            issues.append(f"output check error: {e!r}")
        if time.time() - last_status > 600:
            check_gpus(issues)
            free = shutil.disk_usage(ROOT).free / 2 ** 30
            if free < 20:
                issues.append(f"low disk space: {free:.0f} GB free")
            p = progress()
            log("progress " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in p.items()) + f"  jobs OK {n_ok}  disk {free:.0f} GB")
            last_status = time.time()
        new = [i for i in issues if i not in reported]
        save()
        if new:
            for i in new:
                reported.add(i)
                log("PROBLEM " + i)
            save()
            print("PROBLEM\n" + "\n".join(new), flush=True)
            sys.exit(2)
        if any("FU_B_DONE" in s for s in logs.values()):
            p = progress()
            log("ALL_DONE " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in p.items()))
            print("ALL_DONE " + json.dumps(p), flush=True)
            sys.exit(0)
        time.sleep(120)


if __name__ == "__main__":
    main()
