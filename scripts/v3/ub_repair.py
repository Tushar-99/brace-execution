"""UrgencyBench: resubmit the failed lines of finished, failed evaluation packs when they failed because the shared file
system dropped (GlusterFS FUSE: "Transport endpoint is not connected", stale handle, I/O error). ub_eval.py skips finished
runs, so a resubmitted line only redoes what is missing. A run whose parquet exists without its counts.json (the write
failed in between) is deleted first, if older than 10 minutes. Lines that failed for any other reason are listed, not
resubmitted; a line is resubmitted at most four times; a line whose log has neither a traceback nor an exit line
(the log write itself failed) counts as a file-system failure. Failed lines of packs that are still running are resubmitted too (each
line's runs are its own; finished runs are skipped).

  python ub_repair.py [--dry]     (run on the login node; state in logs/v6/repair.json)
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from ub_registry import V3

L = V3 / "logs/v6"
SCR = Path("/tmp/claude-1917/-users-home-s24124/1d75f057-7af8-41d7-94a3-4d2cae10eba7/scratchpad")
X_GEN = "n[31,49-56,59-64,80-81,85,101-103,105-109,112,120,139,154,174,176-177]"
FS_ERR = re.compile(r"Transport endpoint is not connected|Stale file handle|Errno 107|Errno 116|Errno 5\]|"
                    r"Input/output error|Software caused connection abort")
DONE = {"COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "CANCELLED"}


def exclude(task):
    if task == "CRYPTO":
        return (SCR / "crypto_exclude.txt").read_text().strip()
    if task in ("NQ", "NQ-HO40"):
        return (SCR / "v5_exclude.txt").read_text().strip()
    return X_GEN


GPU_TASKS = set(Path("/wd/users/s24124/brace_v3/logs/v6/gpu_tasks.txt").read_text().split()) \
    if Path("/wd/users/s24124/brace_v3/logs/v6/gpu_tasks.txt").exists() else set()


def retry(fn, n=30):
    for k in range(n):
        try:
            return fn()
        except OSError:
            if k == n - 1:
                raise
            time.sleep(20)


def cmd_files():
    """job id -> (command file, nice) from jobs.txt ('eval pack J: TASK nice N ... (FILE)') and repair records."""
    m = {}
    for line in (L / "jobs.txt").read_text().splitlines():
        r = re.match(r"eval pack (\d+): (\S+) nice (\d+) .*\((\S+\.txt)\)", line)
        if r:
            m[r.group(1)] = (L / "packs/eval" / r.group(4), int(r.group(3)))
    return m


def main(dry=False):
    st_path = L / "repair.json"
    state = json.loads(st_path.read_text()) if st_path.exists() else {"repaired": {}, "tries": {}, "other": {}}
    jobs = json.loads((L / "eval_jobs.json").read_text())
    q = subprocess.run(["sacct", "-n", "-X", "-P", "-j", ",".join(jobs), "-o", "JobID,State"], capture_output=True,
                       text=True).stdout
    states = {a: b.split()[0] for a, b in (x.split("|") for x in q.split("\n") if "|" in x)}
    files = cmd_files()
    state.setdefault("handled", {})
    todo = {}
    for j in jobs:
        s = states.get(j, "")
        if j in state["repaired"] or s in ("COMPLETED", "PENDING", ""):
            continue
        finished = s in DONE
        f, nice = files[j]
        lines = [x for x in f.read_text().splitlines() if x.strip()]
        fs_lines, other = [], []
        for n, line in enumerate(lines, 1):
            key = f"{f.name}:{n}"
            if key in state["handled"]:
                continue
            rc = f.with_name(f.name + ".logs") / f"{n}.rc"
            if rc.exists() and rc.read_text().strip() == "0":
                continue
            if not rc.exists() and not finished:  # still running (or not started) inside a live pack
                continue
            out = f.with_name(f.name + ".logs") / f"{n}.out"
            log = out.read_text(errors="replace") if out.exists() else ""
            lost = not re.search(r"(?m)^(Traceback|\d{4}-\d\d-\d\d \d\d:\d\d:\d\d exit )", log)   # log itself lost
            if (FS_ERR.search(log) or lost or s in ("NODE_FAIL", "CANCELLED") or not rc.exists()) \
                    and state["tries"].get(key, 0) < 4:
                fs_lines.append((key, line))
            else:
                other.append(key)
        if other:
            state["other"][j] = sorted(set(state["other"].get(j, []) + other))
        task = lines[0].split()[2]
        if task in GPU_TASKS:                       # moved to the GPU pool (amendment 5): its lines run there
            state["repaired"][j] = "task in the GPU pool (amendment 5)"
            state["other"].pop(j, None)
            continue
        if fs_lines:
            todo.setdefault((task, nice), []).append((j, fs_lines))
        if finished and not fs_lines and not other:
            state["repaired"][j] = "all failed lines handled"
    now, removed = time.time(), []
    for (task, nice), items in todo.items():
        for _, fl in items:                       # incomplete runs of these lines' output folders
            for _, line in fl:
                _, _, t, setting, draw = line.split()[:5]
                d = V3 / "out/BENCH" / t / setting / draw
                for p in d.glob("*.parquet"):
                    if not p.with_name(p.name[:-8] + ".counts.json").exists() and now - p.stat().st_mtime > 600:
                        removed.append(str(p))
                        if not dry:
                            p.unlink()
    removed = sorted(set(removed))
    subs = []
    for (task, nice), items in sorted(todo.items()):
        fl = [x for _, f in items for x in f]
        src = [j for j, _ in items]
        for i in range(0, len(fl), 12):
            part = fl[i:i + 12]
            k = len(list((L / "packs/eval").glob(f"repair_{task}_n{nice}_*.txt")))
            f = L / f"packs/eval/repair_{task}_n{nice}_{k:03d}.txt"
            cmd = ["sbatch", "--parsable", "-p", "lowpr", "-x", exclude(task), "-c", str(len(part)), "-t", "1-00:00:00",
                   f"--nice={nice}", "-J", f"ubE_{task}_{nice}", "-o", str(L / f"eval_{task}_n{nice}_%j.out"),
                   str(V3 / "code/scripts/v3/ub_pack.sbatch"), str(f), str(len(part))]
            if dry:
                print(" ".join(cmd[:-3]), "|", len(part), "lines from", src)
                continue
            retry(lambda: f.write_text("\n".join(line for _, line in part) + "\n"))
            j = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            subs.append(j)
            for key, _ in part:
                state["tries"][key] = state["tries"].get(key, 0) + 1
                state["handled"][key] = j
            msg = (f"eval pack {j}: {task} nice {nice} dep none lines {len(part)} ({f.name}) "
                   f"[repair of {' '.join(src)}: shared file system dropped]\n")
            retry(lambda: open(L / "jobs.txt", "a").write(msg))
            retry(lambda: st_path.write_text(json.dumps(state, indent=1) + "\n"))      # saved after every submission
            retry(lambda: (L / "eval_jobs.json").write_text(json.dumps(jobs + subs)))
    if not dry:
        if subs:
            retry(lambda: (L / "eval_jobs.json").write_text(json.dumps(jobs + subs)))
        if removed:
            with open(L / "jobs.txt", "a") as fh:      # noqa: SIM115
                fh.write(f"# {time.strftime('%F %T')} repair: removed {len(removed)} incomplete runs (parquet without "
                         f"counts.json): {' '.join(Path(r).relative_to(V3 / 'out/BENCH').as_posix() for r in removed)}\n")
        retry(lambda: st_path.write_text(json.dumps(state, indent=1) + "\n"))
    print(json.dumps({"submitted": subs, "removed": len(removed), "other_failures": state["other"]}))


if __name__ == "__main__":
    main("--dry" in sys.argv)
