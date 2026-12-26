"""UrgencyBench on the DGX B200 (PLAN_V6 amendment 5): adaptive launcher that keeps one GPU as full as it can.

  python ub_dgx_launch.py CMDFILE LOGDIR [PMAX]
Each line of CMDFILE: ROOT SCRIPT ARGS... (as ub_pack.sbatch; ARGS[0] after ub_eval.py/ub_gate_run.py names the task).
A new line starts whenever fewer than PMAX lines run (default: the job's CPUs) and the GPU has room for the line's task
(GPU memory reserved per running line from MEM_GB, checked against nvidia-smi). Finished runs are skipped by ub_eval.py,
so a failed line can simply be run again. Every minute GPU utilisation and memory go to LOGDIR/gpu.csv.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

MEM_GB = {"NQ-HO40": 4.5, "NQ": 10.0, "CRYPTO": 14.0, "default": 10.0}     # updated from measured use (gpu.csv)
PY = os.environ.get("UB_PY", str(Path.home() / "brace_dgx/work/BRACE/.venv/bin/python"))


def gpu():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split("\n")[0]
    u, m, t = (float(x) for x in q.split(","))
    return u, m / 1024, t / 1024


def task_of(line):
    a = line.split()
    s = a[1]
    if s == "ub_gate_run.py":
        return a[3]
    return a[2] if s in ("ub_eval.py", "ub_trace_files.py") else "default"


def main(cmdfile, logdir, pmax=None):
    pmax = int(pmax or os.environ.get("SLURM_CPUS_PER_TASK", 24))
    logd = Path(logdir)
    logd.mkdir(parents=True, exist_ok=True)
    lines = [x for x in Path(cmdfile).read_text().splitlines() if x.strip()]
    queue = list(enumerate(lines, 1))
    run, t_log, t_start = {}, 0.0, 0.0
    base = os.environ.copy()
    base.update(BRACE_DEVICE="cuda", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    while queue or run:
        for n, (p, task, fh) in list(run.items()):
            rc = p.poll()
            if rc is not None:
                fh.write(f"{time.strftime('%F %T')} exit {rc}\n")
                fh.close()
                (logd / f"{n}.rc").write_text(f"{rc}\n")
                del run[n]
        now = time.time()
        if now - t_log > 60:
            u, m, t = gpu()
            with open(logd / "gpu.csv", "a") as fh:
                fh.write(f"{time.strftime('%F %T')},{u:.0f},{m:.1f},{t:.1f},{len(run)},{len(queue)}\n")
            t_log = now
        if queue and len(run) < pmax and now - t_start > 20:
            n, line = queue[0]
            task = task_of(line)
            need = MEM_GB.get(task, MEM_GB["default"])
            _, used, total = gpu()
            reserved = sum(MEM_GB.get(tk, MEM_GB["default"]) for _, tk, _ in run.values())
            if max(used, reserved) + need <= total - 2:
                queue.pop(0)
                root, script, *args = line.split()
                env = dict(base, BRACE_ROOT=root)
                fh = open(logd / f"{n}.out", "w")
                fh.write(f"{os.uname().nodename} {time.strftime('%F %T')} root={root} {script} {' '.join(args)}\n")
                fh.flush()
                p = subprocess.Popen([PY, "-u", script, *args], cwd=env["UB_SCRIPTS"], env=env, stdout=fh,
                                     stderr=subprocess.STDOUT)
                run[n] = (p, task, fh)
                t_start = now
        time.sleep(5)
    rcs = [int((logd / f"{n}.rc").read_text()) for n in range(1, len(lines) + 1)]
    print(f"{time.strftime('%F %T')} done: {sum(r == 0 for r in rcs)} of {len(rcs)} lines exit 0", flush=True)
    sys.exit(0 if all(r == 0 for r in rcs) else 1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
