"""Parallel job scheduler over GPUs (subprocess per job, resumable via the run registry).

Usage: python scripts/run_jobs.py jobs.jsonl [--gpus 0,1] [--per-gpu 2]
Each line of jobs.jsonl is a job spec understood by brace.exp.job.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN = Path(os.environ["BRACE_ROOT"]).resolve() if os.environ.get("BRACE_ROOT") else ROOT   # study root: its own logs and claims
from brace.utils.common import run_done  # noqa: E402


def job_rid(j):
    if j["kind"] == "train":
        tag = j.get("tag", "")
        return f"{j['method']}@{j.get('family', 'qrr')}{('_' + tag) if tag else ''}_s{j.get('seed', 0)}"
    return j.get("rid", j["fn"])


HOST = os.uname().nodename
STALE_SEC = 6 * 3600          # a job claimed on another host with no log activity for this long is abandoned


def _claim_alive(rid: str) -> bool:
    """True if the job is claimed by a runner that still appears to be working on it.
    Claims hold 'runner_pid gpuX [host]'; claims without a host were written on n65 (the main node)."""
    c = RUN / "logs" / "claims" / f"{rid}.claim"
    try:
        parts = c.read_text().split()
    except FileNotFoundError:
        return False
    host = parts[2] if len(parts) > 2 else "n65.cluster.iitmandi.ac.in"
    if not parts or not parts[0].isdigit():
        return False                                   # e.g. a manual 'deferred' marker
    if host == HOST:
        if int(parts[0]) == os.getpid():
            return False                               # our own claims: those jobs have already exited
        try:
            os.kill(int(parts[0]), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    log = RUN / "logs" / "jobs" / f"{rid}.log"
    t = log.stat().st_mtime if log.exists() else c.stat().st_mtime
    return time.time() - t < STALE_SEC


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _stop_at(jobs):
    """v2: a runner inside a time-limited SLURM job stops claiming new jobs near the job's end, so that no job is cut off
    half-way (training jobs take up to ~3.5 h, evaluation jobs < 1 h); the jobs left go to other runners or a later job."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        import datetime as dt
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%e"], capture_output=True, text=True, timeout=60).stdout
        end = dt.datetime.strptime(out.strip(), "%Y-%m-%dT%H:%M:%S").timestamp()
    except Exception:
        return None
    # BRACE_STOP_MARGIN (seconds) overrides the margin for lists of short jobs (2026-11-19: A9 replay checks)
    margin = os.environ.get("BRACE_STOP_MARGIN")
    return end - (float(margin) if margin else (4 * 3600 if any(j["kind"] == "train" for j in jobs) else 3600))


def wait_for_claimed(jobs, poll=60, label=""):
    """Barrier across runners on several hosts: wait until no job of the list is still in progress elsewhere."""
    rids = [(("train" if j["kind"] == "train" else "calls"), job_rid(j)) for j in jobs]
    announced = False
    while True:
        busy = [r for e, r in rids if not run_done(e, r) and _claim_alive(r)]
        if not busy:
            return
        if not announced:
            print(f"waiting for {len(busy)} job(s) {label} running elsewhere: {', '.join(busy[:8])}", flush=True)
            announced = True
        time.sleep(poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per-gpu", type=int, default=2)
    # Heavy jobs (slow simulators) are only started on the GPUs listed here, so they cannot land on a
    # slower / shared GPU and straggle for hours. Defaults come from the environment so run_all.py
    # needs no change: BRACE_HEAVY_REGEX='^(a3@|stack@hawkes)' BRACE_HEAVY_GPUS=1
    ap.add_argument("--heavy-regex", default=os.environ.get("BRACE_HEAVY_REGEX", ""))
    ap.add_argument("--heavy-gpus", default=os.environ.get("BRACE_HEAVY_GPUS", ""))
    # skip the final cross-host barrier (lets a runner move on to its next list while others finish)
    ap.add_argument("--no-barrier", action="store_true")
    a = ap.parse_args()
    # v2: a list can be gated on a marker file (<list>.wait holds the marker's path): every runner waits for the marker,
    # so evaluation never starts on simulators that are still being rebuilt (2026-11-18: FB -> META rebuild)
    gate = Path(a.jobs + ".wait")
    if gate.exists():
        mk = Path(gate.read_text().strip())
        if not mk.exists():
            print(f"waiting for {mk} before {Path(a.jobs).name}", flush=True)
        while gate.exists() and not mk.exists():
            time.sleep(60)
    # per-host override, read when a runner starts (lets later phases avoid a throttled GPU without restarts):
    # logs/runner_policy.json = {"<hostname>": {"heavy_gpus": "1", "heavy_regex": "..."}}
    pol_f = RUN / "logs" / "runner_policy.json"
    if pol_f.exists():
        pol = json.load(open(pol_f)).get(HOST) or {}
        a.heavy_regex = pol.get("heavy_regex", a.heavy_regex)
        a.heavy_gpus = pol.get("heavy_gpus", a.heavy_gpus)
        if pol:
            print(f"runner policy for {HOST}: heavy_gpus={a.heavy_gpus} heavy_regex={a.heavy_regex}", flush=True)
    import re
    heavy_re = re.compile(a.heavy_regex) if a.heavy_regex else None
    heavy_gpus = set(a.heavy_gpus.split(",")) if a.heavy_gpus else None

    def allowed(j, g):
        return heavy_re is None or heavy_gpus is None or g in heavy_gpus or not heavy_re.search(j["rid"])
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    todo = []
    for j in jobs:
        j["rid"] = job_rid(j)
        exp = "train" if j["kind"] == "train" else "calls"
        if run_done(exp, j["rid"]):
            continue
        todo.append(j)
    print(f"{len(todo)} of {len(jobs)} jobs to run", flush=True)
    slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
    running = {}
    claims = RUN / "logs" / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    # v2: claims left by a runner on this host that no longer exists (e.g. a SLURM job that hit its time limit) would
    # block those jobs for good (claims are created with O_EXCL): release them
    for j in todo:
        c = claims / f"{j['rid']}.claim"
        try:
            parts = c.read_text().split()
        except FileNotFoundError:
            continue
        host = parts[2] if len(parts) > 2 else "n65.cluster.iitmandi.ac.in"
        if host == HOST and parts and parts[0].isdigit() and not _pid_alive(int(parts[0])):
            c.unlink(missing_ok=True)
            print(f"released stale claim {j['rid']} (runner {parts[0]} gone)", flush=True)
    stop_at = _stop_at(todo)
    if stop_at:
        print(f"no new jobs after {time.strftime('%F %T', time.localtime(stop_at))} (end of SLURM job {os.environ['SLURM_JOB_ID']} minus margin)", flush=True)
    logdir = RUN / "logs" / "jobs"
    logdir.mkdir(parents=True, exist_ok=True)
    env0 = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLCONFIGDIR=str(ROOT / ".mplcache"))
    t0 = time.time()
    done = failed = 0
    while todo or running:
        if stop_at and todo and time.time() > stop_at:
            print(f"[{time.time() - t0:7.0f}s] stop time reached: {len(todo)} job(s) left to other runners", flush=True)
            todo = []
        for i, g in enumerate(slots):
            while i not in running and todo:
                k = next((n for n, jj in enumerate(todo) if allowed(jj, g)), None)
                if k is None:
                    break
                j = todo.pop(k)
                exp = "train" if j["kind"] == "train" else "calls"
                claim = claims / f"{j['rid']}.claim"
                if run_done(exp, j["rid"]):
                    continue
                try:                       # atomic claim: several runners may share one job list
                    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, f"{os.getpid()} gpu{g} {HOST}".encode())
                    os.close(fd)
                except FileExistsError:
                    continue
                env = dict(env0, CUDA_VISIBLE_DEVICES=g)
                f = open(logdir / f"{j['rid']}.log", "w")
                p = subprocess.Popen([os.environ.get("BRACE_PY", sys.executable), "-u", "-m", "brace.exp.job", json.dumps(j)],   # v2: no .venv in this folder
                                     stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
                running[i] = (p, j, time.time(), f)
                break
        for i in list(running):
            p, j, ts, f = running[i]
            if p.poll() is not None:
                f.close()
                ok = p.returncode == 0
                if not ok:
                    (claims / f"{j['rid']}.claim").unlink(missing_ok=True)   # allow a retry
                done += ok
                failed += (not ok)
                print(f"[{time.time() - t0:7.0f}s] {'OK ' if ok else 'ERR'} {j['rid']} ({time.time() - ts:.0f}s) "
                      f"done={done} failed={failed} left={len(todo)}", flush=True)
                if not ok and j.get("_attempt", 1) < 2:          # one retry (e.g. transient GPU OOM)
                    j["_attempt"] = j.get("_attempt", 1) + 1
                    todo.append(j)
                del running[i]
        time.sleep(2)
    # other runners (e.g. a SLURM node) may still hold jobs of this list: do not let the next phase start early
    if not a.no_barrier:
        wait_for_claimed(jobs, label=f"of {Path(a.jobs).name}")
    print(f"[{time.time() - t0:7.0f}s] all jobs of {Path(a.jobs).name} finished", flush=True)


if __name__ == "__main__":
    main()
