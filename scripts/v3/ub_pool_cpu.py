"""UrgencyBench on CPUs: memory-aware launcher for one node job, drawing lines from a shared pool (self-healing).

  python ub_pool_cpu.py POOL_FILE CLAIMS_DIR LOGS_DIR [PMAX]
POOL_FILE lines: ROOT SCRIPT ARGS... (as ub_pack.sbatch). A line is claimed (CLAIMS_DIR/<n>, O_EXCL, job id + host) and
started when fewer than PMAX lines run (default: the job's CPUs) and the node's available memory covers the line's task
(MEM_GB, plus the memory still to be taken by the lines running: MEM_GB of their task minus what they hold now; the
environment build takes up to two hours while the file system is slow, so a fixed window undercounts). A line that exits non-zero is run
again (at most RETRIES more times; ub_eval.py skips finished runs, so a rerun only redoes what is missing). Logs and exit
codes: LOGS_DIR/<n>.out|.rc (node-local /tmp if the name cannot be written). Claims of jobs that ended are taken over.
Both folders must exist beforehand (while a GlusterFS brick is down, a name that hashes to it cannot be created).
With $UB_POOLS_FILE (the supervisor's list of pools, newest last), a job whose pool has nothing left to claim draws from
the newest pool (lines of the old pool it still runs finish there), so no CPU of the job idles while a pool runs dry.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

MEM_GB = {"CRYPTO": 14.0, "NQ": 8.0, "NQ-HO40": 6.0, "IEX-26": 6.0, "IEX-25": 5.0, "PSX": 3.0, "BX": 3.0,
          "CHIX": 4.0, "default": 8.0}
RETRIES = 2
PY = os.environ.get("BRACE_PYTHON", "/wd/users/s24124/BRACE/.venv/bin/python")
V = "/wd/users/s24124/brace_v3/code"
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


def mem_avail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def rss_gb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def task_of(line):
    a = line.split()
    if a[1] == "ub_eval.py":
        return a[2]
    if a[1] == "ub_gate_run.py":
        return a[3]
    if a[1] == "v4d_eval.py":
        return "NQ"
    return "default"


def alive(job):
    if job == JOB:
        return True
    r = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    return r.returncode != 0 or r.stdout.strip() in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING")


def claim(cl, n):
    try:
        fd = os.open(cl / str(n), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{JOB} {HOST} {time.strftime('%F %T')}\n".encode())
        os.close(fd)
        return True
    except OSError:                                        # taken, or name on a brick that is down
        return False


def start(n, line, logd, tries):
    root, script, *args = line.split()
    env = dict(os.environ, BRACE_ROOT=root, BRACE_DEVICE="cpu", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=f"{V}/src:{A}/scripts:{V}/scripts/v3", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", A13_OUT=f"{V[:-5]}/out",
               A13_TRAIN_CKPT=f"{V[:-5]}/trained/links")
    try:
        fh = open(logd / f"{n}.out", "a")
    except OSError:
        fh = open(f"/tmp/ublog_{JOB}_{n}.out", "a")
    try:
        fh.write(f"{HOST} {time.strftime('%F %T')} job {JOB} try {tries + 1} root={root} {script} {' '.join(args)}\n")
        fh.flush()
    except OSError:
        pass
    p = subprocess.Popen([PY, "-u", script, *args], cwd=f"{V}/scripts/v3", env=env, stdout=fh, stderr=subprocess.STDOUT)
    return p, fh


class Pool:
    def __init__(self, pool, claims, logs):
        self.name, self.cl, self.logd = Path(pool).stem, Path(claims), Path(logs)
        assert retry(lambda: self.cl.is_dir()) and retry(lambda: self.logd.is_dir()), (self.cl, self.logd)
        self.lines = retry(lambda: [x for x in Path(pool).read_text().splitlines() if x.strip()])


def newest_pool(cur):
    """$UB_POOLS_FILE (the supervisor's list of pools, newest last): the newest pool, if it is not the current one."""
    f = os.environ.get("UB_POOLS_FILE")
    if not f:
        return None
    try:
        name = [x for x in Path(f).read_text().split() if x][-1]
        if name == cur.name:
            return None
        d = cur.cl.parent
        return Pool(d / f"{name}.txt", d / f"{name}_claims", d / f"{name}_logs")
    except (OSError, IndexError, AssertionError):
        return None


def main(pool, claims, logs, pmax=None):
    cur = Pool(pool, claims, logs)
    pmax = int(pmax or os.environ.get("SLURM_CPUS_PER_TASK", 4))
    run, pending_rc, tries, t_start = {}, {}, {}, 0.0            # keys: (pool, line number)
    print(f"{HOST} {time.strftime('%F %T')} job {JOB}: pool {cur.name}, {len(cur.lines)} lines, PMAX {pmax}, "
          f"mem {mem_avail():.0f} GB", flush=True)
    while True:
        for key, (p, task, fh, t0, pl) in list(run.items()):
            rc = p.poll()
            if rc is None:
                continue
            try:
                fh.write(f"{time.strftime('%F %T')} exit {rc}\n")
                fh.close()
            except OSError:
                pass
            del run[key]
            n = key[1]
            if rc != 0 and tries.get(key, 0) < RETRIES:
                tries[key] = tries.get(key, 0) + 1
                time.sleep(30)
                p2, fh2 = start(n, pl.lines[n - 1], pl.logd, tries[key])
                run[key] = (p2, task, fh2, time.time(), pl)
            else:
                pending_rc[key] = (rc, pl)
        for key, (rc, pl) in list(pending_rc.items()):
            try:
                (pl.logd / f"{key[1]}.rc").write_text(f"{rc}\n")
                del pending_rc[key]
            except OSError:
                pass
        now = time.time()
        if len(run) < pmax and now - t_start > 20:
            try:
                claimed = set(os.listdir(cur.cl))
                done = {int(f[:-3]) for f in os.listdir(cur.logd) if f.endswith(".rc")} | \
                       {k[1] for k in pending_rc if k[0] == cur.name}
            except OSError:
                time.sleep(30)
                continue
            mine = {k[1] for k in run if k[0] == cur.name}
            todo = [n for n in range(1, len(cur.lines) + 1) if str(n) not in claimed and n not in done]
            if not todo:
                for c in claimed:                          # take over claims of jobs that ended
                    if c.isdigit() and int(c) not in done and int(c) not in mine:
                        try:
                            job = (cur.cl / c).read_text().split()[0]
                            if not alive(job):
                                (cur.cl / c).unlink()
                        except (OSError, IndexError):
                            pass
                nxt = newest_pool(cur)                     # the supervisor wrote a newer pool: draw from it
                if nxt is not None:
                    print(f"{time.strftime('%F %T')} {HOST} job {JOB}: switching to pool {nxt.name} "
                          f"({len(nxt.lines)} lines)", flush=True)
                    cur, t_start = nxt, 0.0
                    continue
            free = mem_avail() - sum(max(0.0, MEM_GB.get(t, MEM_GB["default"]) - rss_gb(p.pid))
                                     for p, t, _, _, _ in run.values())
            for n in todo:
                task = task_of(cur.lines[n - 1])
                if free - 4 < MEM_GB.get(task, MEM_GB["default"]):
                    continue
                if not claim(cur.cl, n):
                    continue
                p, fh = start(n, cur.lines[n - 1], cur.logd, 0)
                run[(cur.name, n)] = (p, task, fh, now, cur)
                t_start = now
                break
            if not todo and not run and not pending_rc:
                break
        time.sleep(5)
    print(f"{time.strftime('%F %T')} {HOST} job {JOB}: nothing left for this job", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
