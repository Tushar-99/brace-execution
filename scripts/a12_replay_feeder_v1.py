"""A12: start the cluster replay of the fill-calibrated policies while the DGX is still training (one feeder cycle).

The CPU replay lists jobs_a12_evr.jsonl of the fill-calibrated roots are gated on A12_TRAIN_SYNCED (all of a root's
training copied back). This feeder releases each evr job as soon as every policy it evaluates is trained and copied back
to the cluster, together with what those policies load (hybrids / ensembles: every policy of the earlier training lists),
writes the released jobs unchanged into batch lists jobs_a12_evq<k>.jsonl and submits CPU workers for them while the
user's 300-CPU cap has room (longest chunks first: main, nas40, iex, chix). The jobs keep their run ids, so a job done
from a batch counts as done in evr (and the evr workers skip it). Nothing else changes: same job lines, same code.
Also releases claims left by a cluster runner whose SLURM job is gone (e.g. a preempted lowpr worker).

  python scripts/a12_replay_feeder.py [--dry-run]       (cheap: reads JSON files and squeue; run from n65 in a loop)
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

A = Path("/wd/users/s24124/BRACE_A12")
F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
ROOTS = ["main", "nas40", "iex", "chix"]          # longest replay chunks first
CAP, CPW, SLOTS_MAX = 300, 2, 6                   # user CPU cap; CPUs per replay process (2 torch threads); slots / worker
STATE = A / "logs" / "feeder_state.json"
DRY = "--dry-run" in sys.argv


def say(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def done(R, exp, rid):
    try:
        return json.load(open(R / "results" / "runs" / exp / f"{rid}.json")).get("status") == "done"
    except Exception:
        return False


def my_jobs():
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", "s24124"), "-h", "-o", "%i|%T|%C|%N"],
                         capture_output=True, text=True, timeout=60).stdout
    rows = [l.split("|") for l in out.splitlines() if l.strip()]
    used = sum(int(r[2]) for r in rows)
    nodes = set()
    for r in rows:
        if r[1] == "RUNNING":
            nodes.update(expand(r[3]))
    return used, nodes, len(rows)


def expand(nl):
    """n[2,5-7],n42 -> {n2, n5, n6, n7, n42}"""
    out = set()
    for m in re.finditer(r"([a-z]+)(\[[^\]]*\]|\d+)", nl):
        pre, body = m.group(1), m.group(2)
        if body.startswith("["):
            for part in body[1:-1].split(","):
                if "-" in part:
                    a, b = part.split("-")
                    out.update(f"{pre}{i}" for i in range(int(a), int(b) + 1))
                else:
                    out.add(f"{pre}{part}")
        else:
            out.add(pre + body)
    return out


def release_stale(R, live_nodes):
    cl = R / "logs" / "claims"
    if not cl.exists():
        return 0
    n = 0
    for c in cl.glob("eval_rp*.claim"):
        rid = c.name[:-6]
        if done(R, "calls", rid):
            continue
        try:
            parts = c.read_text().split()
            age = time.time() - c.stat().st_mtime
        except FileNotFoundError:
            continue
        host = parts[2].split(".")[0] if len(parts) > 2 else ""
        if re.fullmatch(r"n\d+", host) and host not in live_nodes and age > 900:
            say(f"{R.name}: stale claim {rid} (runner {parts[0]} on {host}, no job of ours there) released")
            if not DRY:
                c.unlink(missing_ok=True)
            n += 1
    return n


def ready_jobs(ds, emitted):
    R = A / ds
    evr = R / "logs" / "jobs_a12_evr.jsonl"
    if not evr.exists():
        return [], "no evr list yet"
    tiers = {}
    for k, l in enumerate(("tA", "tB", "tC")):
        p = R / "logs" / f"jobs_a12_{l}.jsonl"
        for x in open(p):
            if x.strip():
                j = json.loads(x)
                t = j.get("tag", "")
                tiers[f"{j['method']}@{j.get('family', 'qrr')}{('_' + t) if t else ''}_s{j.get('seed', 0)}"] = k
    orig = A / f"{ds}_orig" / "checkpoints" / "policies"

    def pol_ok(rid):
        if not done(R, "train", rid):
            return False
        if os.path.lexists(orig / f"{rid}.pt") and not (R / "checkpoints" / "policies" / f"{rid}.pt").exists():
            return False                       # a learned policy whose checkpoint has not been copied back yet
        return True

    tier_ok = []
    for k in range(3):
        tier_ok.append(all(pol_ok(r) for r, t in tiers.items() if t == k))
    jobs = [json.loads(x) for x in open(evr) if x.strip()]
    out, unknown = [], set()
    for j in jobs:
        rid = j["rid"]
        if rid in emitted or done(R, "calls", rid) or (R / "logs" / "claims" / f"{rid}.claim").exists():
            continue
        ok = True
        for r in j["kwargs"]["rids"]:
            t = tiers.get(r)
            if t is None:
                unknown.add(r)
                ok = False
                break
            if not pol_ok(r) or (t >= 1 and not tier_ok[0]) or (t >= 2 and not tier_ok[1]):
                ok = False
                break
        if ok:
            out.append(j)
    note = f"tiers done A/B/C {tier_ok}" + (f"; rids outside the training lists: {sorted(unknown)[:3]}" if unknown else "")
    return out, note


def main():
    st = json.load(open(STATE)) if STATE.exists() else {"emitted": {}, "batch": {}}
    used, live, njobs = my_jobs()
    for ds in ROOTS:
        release_stale(A / ds, live)
    free_slots = max(0, (CAP - used) // CPW)
    say(f"cap: {used}/{CAP} CPUs in use or pending ({njobs} jobs) -> room for {free_slots} replay processes")
    plan = []
    for ds in ROOTS:
        em = set(st["emitted"].get(ds, []))
        rj, note = ready_jobs(ds, em)
        say(f"{ds}: {len(rj)} replay jobs ready and not yet released ({note})")
        if rj and free_slots > 0:
            take = rj[:free_slots]
            free_slots -= len(take)
            plan.append((ds, take))
    for ds, take in plan:
        k = st["batch"].get(ds, 0) + 1
        lst = A / ds / "logs" / f"jobs_a12_evq{k}.jsonl"
        say(f"{ds}: batch evq{k} with {len(take)} jobs" + (" (dry run)" if DRY else ""))
        if DRY:
            continue
        with open(lst.with_suffix(".tmp"), "w") as f:
            for j in take:
                f.write(json.dumps(j) + "\n")
        os.replace(lst.with_suffix(".tmp"), lst)
        st["batch"][ds] = k
        st["emitted"].setdefault(ds, []).extend(j["rid"] for j in take)
        n = len(take)
        while n > 0:
            s = min(SLOTS_MAX, n)
            n -= s
            r = subprocess.run(["sbatch", "-J", f"a12-feed-{ds}", "-p", "lowpr,week", "-x", "n[36,66,74-79,84,91,105]",
                                "-c", str(CPW * s), f"--export=ALL,ROOT={ds},LISTS=evq{k},SLOTS={s}",
                                str(F / "scripts" / "a12_cpu_worker.sbatch")], capture_output=True, text=True)
            say(f"{ds}: worker ({s} slots): {(r.stdout or r.stderr).strip()}")
        json.dump(st, open(STATE.with_suffix(".tmp"), "w"), indent=0)
        os.replace(STATE.with_suffix(".tmp"), STATE)


if __name__ == "__main__":
    main()
