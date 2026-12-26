"""UrgencyBench on GPUs (PLAN_V6 amendment 5): memory-aware launcher for one node, drawing lines from a shared pool.

  python ub_gpu_launch.py POOL_FILE CLAIMS_DIR LOGS_DIR [PMAX]
POOL_FILE lines: ROOT SCRIPT ARGS... (as ub_pack.sbatch). Claims: CLAIMS_DIR/<n> (O_EXCL; holds job id and host),
logs and exit codes: LOGS_DIR/<n>.out|.rc. Both folders must exist (made beforehand: while a GlusterFS brick is down,
creating a folder whose name hashes to it fails, and launchers must not end up with different folders). Several node jobs can share one pool. A line starts when a GPU of this
job has room for its task (memory reserved per running line from MEM_GB, and checked against nvidia-smi) and fewer than
PMAX lines run (default: the job's CPUs). Claims of jobs that are no longer running are taken over. Failed lines are not
retried here (ub_eval.py skips finished runs, so a line can simply be run again). GPU use goes to POOL_FILE.logs/gpu_<job>.csv.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

MEM_GB = {"NQ-HO40": 3.6, "NQ": 7.2, "CRYPTO": 14.0, "default": 7.2}
PY = os.environ.get("BRACE_PYTHON", "/wd/users/s24124/BRACE/.venv/bin/python")
V = os.environ.get("UB_CODE", "/wd/users/s24124/brace_v3/code")
A = "/wd/users/s24124/BRACE_v2/review_A13"
JOB = os.environ.get("SLURM_JOB_ID", "local")
HOST = os.uname().nodename.split(".")[0]


def retry(fn, n=90, wait=20):
    for k in range(n):
        try:
            return fn()
        except OSError:
            if k == n - 1:
                raise
            time.sleep(wait)


def gpus():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split("\n")
    out = {}
    for x in q:
        i, u, m, t = (s.strip() for s in x.split(","))
        out[i] = (float(u), float(m) / 1024, float(t) / 1024)
    return out


def task_of(line):
    a = line.split()
    if a[1] == "ub_gate_run.py":
        return a[3]
    return a[2] if a[1] in ("ub_eval.py", "ub_trace_files.py") else "default"


def alive(job):
    if job == JOB:
        return True
    r = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    return r.returncode != 0 or r.stdout.strip() in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING")


def claim(cl, n):
    p = cl / str(n)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{JOB} {HOST} {time.strftime('%F %T')}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except OSError:                                        # name on a brick that is down: try this line later
        return False


def main(pool, claims, logs, pmax=None):
    pool = Path(pool)
    pmax = int(pmax or os.environ.get("SLURM_CPUS_PER_TASK", 4))
    cl, logd = Path(claims), Path(logs)
    assert retry(lambda: cl.is_dir()) and retry(lambda: logd.is_dir()), (cl, logd)
    lines = retry(lambda: [x for x in pool.read_text().splitlines() if x.strip()])
    vis = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g != ""]
    run, t_log, t_start, pending_rc = {}, 0.0, 0.0, {}
    while True:
        for n, (p, g, task, fh) in list(run.items()):
            rc = p.poll()
            if rc is not None:
                try:
                    fh.write(f"{time.strftime('%F %T')} exit {rc}\n")
                    fh.close()
                except OSError:
                    pass
                pending_rc[n] = rc
                del run[n]
        for n, rc in list(pending_rc.items()):            # exit codes not yet written (file system drops)
            try:
                (logd / f"{n}.rc").write_text(f"{rc}\n")
                del pending_rc[n]
            except OSError:
                pass
        now = time.time()
        g_now = gpus()
        if now - t_log > 60:
            try:
                with open(logd / f"gpu_{JOB}.csv", "a") as fh:
                    for i in vis:
                        u, m, t = g_now.get(i, (0, 0, 0))
                        fh.write(f"{time.strftime('%F %T')},{HOST},{i},{u:.0f},{m:.1f},{t:.1f},"
                                 f"{sum(1 for x in run.values() if x[1] == i)}\n")
                t_log = now
            except OSError:
                pass
        started = False
        if len(run) < pmax and now - t_start > 15:
            claimed = retry(lambda: set(os.listdir(cl)))
            done = retry(lambda: {int(f[:-3]) for f in os.listdir(logd) if f.endswith(".rc")}) | set(pending_rc)
            todo = [n for n in range(1, len(lines) + 1) if str(n) not in claimed and n not in done]
            if not todo:                                   # take over claims of jobs that are gone
                for c in claimed:
                    if c.isdigit() and int(c) not in done and int(c) not in run:
                        try:
                            job = (cl / c).read_text().split()[0]
                        except (OSError, IndexError):
                            continue
                        if not alive(job):
                            try:
                                (cl / c).unlink()
                            except OSError:
                                pass
            for n in todo:
                task = task_of(lines[n - 1])
                need = MEM_GB.get(task, MEM_GB["default"])
                best = None
                for i in vis:
                    u, used, total = g_now.get(i, (0, 99, 0))
                    res = sum(MEM_GB.get(x[2], MEM_GB["default"]) for x in run.values() if x[1] == i)
                    room = total - 0.6 - max(used, res)
                    if room >= need and (best is None or room > best[1]):
                        best = (i, room)
                if best is None:
                    continue
                if not claim(cl, n):
                    continue
                root, script, *args = lines[n - 1].split()
                env = dict(os.environ, BRACE_ROOT=root, BRACE_DEVICE="cuda", CUDA_VISIBLE_DEVICES=best[0],
                           PYTHONPATH=f"{V}/src:{A}/scripts:{V}/scripts/v3", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
                           OMP_NUM_THREADS="1", A13_OUT=f"{V[:-5]}/out", A13_TRAIN_CKPT=f"{V[:-5]}/trained/links")
                try:
                    fh = open(logd / f"{n}.out", "w")
                except OSError:                            # log name on a brick that is down: node-local log
                    fh = open(f"/tmp/ublog_{pool.stem}_{n}.out", "w")
                fh.write(f"{HOST} {time.strftime('%F %T')} job {JOB} gpu {best[0]} root={root} {script} {' '.join(args)}\n")
                fh.flush()
                p = subprocess.Popen([PY, "-u", script, *args], cwd=f"{V}/scripts/v3", env=env, stdout=fh,
                                     stderr=subprocess.STDOUT)
                run[n] = (p, best[0], task, fh)
                t_start = now
                started = True
                break
            if not todo and not run and not pending_rc:
                break
        if not run and not started:
            claimed = retry(lambda: set(os.listdir(cl)))
            done = retry(lambda: {int(f[:-3]) for f in os.listdir(logd) if f.endswith(".rc")}) | set(pending_rc)
            if all(n in done for n in range(1, len(lines) + 1)):
                break
            if all(str(n) in claimed or n in done for n in range(1, len(lines) + 1)):
                time.sleep(60)                             # others hold the rest; wait for take-over or the end
        time.sleep(5)
    print(f"{time.strftime('%F %T')} {HOST} job {JOB}: pool finished or nothing left for this job", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
