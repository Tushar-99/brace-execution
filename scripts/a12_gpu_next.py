"""A12 cluster copies: the next GPU list for one lane of scripts/a12_gpu_worker.sbatch.

  python scripts/a12_gpu_next.py main iex chix nas40      -> prints '<ds> <list>' or nothing (wait); exit 3 = all done

Per root (BRACE_A12/<ds>_cl, in the order given = priority) the lists of scripts/a12_dgx_job.sh: f2 -> g2 (written by the
DGX calibration only for main here) and tA -> tB -> tC -> ev, fd. A list is offered when every earlier list it depends
on is finished and it still has a job that is neither done nor claimed. Finished = every job done or given up (failed
in GIVE_UP runner attempts: the lanes' ERR lines). Markers: A12_TRAIN_DONE once tA, tB, tC are all done, A12_GPU_DONE
once ev and fd are too. A root is skipped once its DGX copy's training reached the cluster first (A12_TRAIN_SYNCED of
BRACE_A12/<ds> older than this copy's A12_TRAIN_DONE, or the latter missing): that copy is then the one of record.
Releases claims of runners whose host no longer runs a job of this user (a lowpr preemption, a time limit).
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

A = Path("/wd/users/s24124/BRACE_A12")
GIVE_UP = 4
DEPS = {"f2": [], "g2": ["f2"], "tA": [], "tB": ["tA"], "tC": ["tB"], "ev": ["tA", "tB", "tC"], "fd": ["tA", "tB", "tC"]}
ORDER = ["f2", "g2", "tA", "tB", "tC", "ev", "fd"]
HOST = os.uname().nodename.split(".")[0]
# v2 (2026-11-22 08:50): tB is offered as soon as every base policy its jobs load is trained (an evolution correction
# loads exactly one base: brace.exp.methods.EVO_METHODS, run_id_of(base, family, seed), ac_cal@qrr_s0 for ac_*), not
# only once all of tA is finished - a job's inputs, and so its result, are the same either way (scheduling only).
EVO_BASE = {"es": None, "ppo_es": "stack", "cma": None, "cem": None, "ga": None, "ppo_cma": "stack", "ppo_cem": "stack",
            "ppo_ga": "stack", "a2c_es": "a2c", "a2c_cma": "a2c", "a2c_cem": "a2c", "a2c_ga": "a2c", "a2c_ars": "a2c",
            "a2c_snes": "a2c", "dqn_es": "ddqn_place", "dqn_cma": "ddqn_place", "dqn_cem": "ddqn_place",
            "dqn_ga": "ddqn_place", "dqn_ars": "ddqn_place", "dqn_snes": "ddqn_place", "ars": None, "snes": None,
            "ppo_ars": "stack", "ppo_snes": "stack", "brace_es": "brace", "a4_es": "a4", "ac_es": "ac_cal",
            "ac_cma": "ac_cal", "ac_cem": "ac_cal", "ac_ga": "ac_cal"}


# v3 (08:55): main's a3 trainings need ~15-25 GB of host memory each (three on n81, 62 GB: oom-kill 08:44): a list whose
# free jobs are all a3 is offered to a lane only if its node has >= 30 GB available.
HEAVY_MEM, HEAVY_MEM_GB = re.compile(r"^a3@"), 30


def mem_avail_gb():
    try:
        for x in open("/proc/meminfo"):
            if x.startswith("MemAvailable:"):
                return int(x.split()[1]) / 2 ** 20
    except Exception:
        pass
    return 1e9


def tb_bases_ready(R, L):
    p = L / "jobs_a12_tB.jsonl"
    if not p.exists():
        return False
    for x in open(p):
        if not x.strip():
            continue
        j = json.loads(x)
        if j["method"] not in EVO_BASE:
            return False                               # unknown dependency: wait for all of tA
        rl = EVO_BASE[j["method"]]
        if rl is None:
            continue
        b = j.get("overrides", {}).get("base_rid", "ac_cal@qrr_s0" if rl == "ac_cal" else
                                       f"{rl}@{j.get('family', 'qrr')}_s{j.get('seed', 0)}")
        if not done(R, "train", b) or not (R / "checkpoints" / "policies" / f"{b}.pt").exists():
            return False
    return True


def rid_of(j):
    if j["kind"] == "train":
        t = j.get("tag", "")
        return "train", f"{j['method']}@{j.get('family', 'qrr')}{('_' + t) if t else ''}_s{j.get('seed', 0)}"
    return "calls", j.get("rid", j.get("fn"))


def done(R, e, r):
    try:
        return json.load(open(R / "results" / "runs" / e / f"{r}.json")).get("status") == "done"
    except Exception:
        return False


def dgx_won(ds):
    s, c = A / ds / "logs" / "A12_TRAIN_SYNCED", A / f"{ds}_cl" / "logs" / "A12_TRAIN_DONE"
    return s.exists() and (not c.exists() or s.stat().st_mtime < c.stat().st_mtime)


def live_hosts():
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", "s24124"), "-h", "-t", "R", "-o", "%N"],
                         capture_output=True, text=True, timeout=60).stdout
    hosts = set()
    for nl in out.split():
        for m in re.finditer(r"([a-z]+)(\[[^\]]*\]|\d+)", nl):
            pre, body = m.groups()
            if body.startswith("["):
                for part in body[1:-1].split(","):
                    a, _, b = part.partition("-")
                    hosts.update(f"{pre}{i}" for i in range(int(a), int(b or a) + 1))
            else:
                hosts.add(pre + body)
    return hosts


def errors(R):
    n = {}
    for f in glob.glob(str(R / "logs" / "a12_gpu_*.out")):
        try:
            for x in open(f, errors="replace"):
                m = re.search(r"\] ERR (\S+) \(", x)
                if m:
                    n[m.group(1)] = n.get(m.group(1), 0) + 1
        except FileNotFoundError:
            pass
    return n


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    roots = sys.argv[1:]
    hosts = None
    all_finished = True
    for ds in roots:
        R = A / f"{ds}_cl"
        L = R / "logs"
        if not R.exists() or dgx_won(ds):
            continue
        err = errors(R)
        state = {}
        for l in ORDER:
            p = L / f"jobs_a12_{l}.jsonl"
            if not p.exists():
                state[l] = None
                continue
            jobs = [rid_of(json.loads(x)) for x in open(p) if x.strip()]
            left = [r for e, r in jobs if not done(R, e, r)]
            gave_up = [r for r in left if err.get(r, 0) >= GIVE_UP]
            free = []
            for r in left:
                if r in gave_up:
                    continue
                c = L / "claims" / f"{r}.claim"
                try:
                    parts = c.read_text().split()
                    age = time.time() - c.stat().st_mtime
                except FileNotFoundError:
                    free.append(r)
                    continue
                host = parts[2].split(".")[0] if len(parts) > 2 else ""
                if host == HOST and parts and parts[0].isdigit() and not pid_alive(int(parts[0])):
                    free.append(r)                     # run_jobs releases a dead runner's claim of its own host
                elif re.fullmatch(r"n\d+", host) and host != HOST and age > 900:
                    hosts = live_hosts() if hosts is None else hosts
                    if host not in hosts:
                        c.unlink(missing_ok=True)
                        print(f"{ds}: released claim {r} of {host} (no job of ours there)", file=sys.stderr)
                        free.append(r)
            state[l] = {"left": len(left), "gave_up": len(gave_up), "free": free}
        fin = lambda l: state.get(l) is not None and state[l]["left"] == state[l]["gave_up"]
        if all(state[l] is not None and state[l]["left"] == 0 for l in ("tA", "tB", "tC")):
            if not (L / "A12_TRAIN_DONE").exists() and not dgx_won(ds):
                (L / "A12_TRAIN_DONE").touch()
                print(f"{ds}: cluster copy's training complete", file=sys.stderr)
        if all(fin(l) for l in ("tA", "tB", "tC", "ev", "fd")):
            if all(state[l]["left"] == 0 for l in ("tA", "tB", "tC", "ev", "fd")) and not (L / "A12_GPU_DONE").exists():
                (L / "A12_GPU_DONE").touch()
            continue
        all_finished = False
        tb_ok = tb_bases_ready(R, L)
        for l in ORDER:
            st = state[l]
            if st is not None and st["free"] and (all(fin(d) for d in DEPS[l]) or (l == "tB" and tb_ok)):
                if all(HEAVY_MEM.search(r) for r in st["free"]) and mem_avail_gb() < HEAVY_MEM_GB:
                    continue
                print(ds, l)
                return 0
    return 3 if all_finished else 0


if __name__ == "__main__":
    sys.exit(main())
