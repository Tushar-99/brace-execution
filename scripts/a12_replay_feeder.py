"""A12: start the cluster replay of the fill-calibrated policies while their training is still running (one feeder cycle).

The CPU replay lists jobs_a12_evr.jsonl / jobs_a12_fr.jsonl of the fill-calibrated roots are gated on the root's
complete training. This feeder releases each evr / fr job as soon as every policy it evaluates is trained and on the
cluster, together with what those policies load (hybrids / ensembles: every policy of the earlier training lists),
writes the released jobs unchanged into batch lists jobs_a12_evq<k>.jsonl and submits CPU workers for them while the
user's 300-CPU cap has room. The jobs keep their run ids, so a job done from a batch counts as done in evr / fr.
Also releases claims left by a cluster runner whose SLURM job is gone (e.g. a preempted lowpr worker).

v2 (2026-11-21 14:00, cluster copies BRACE_A12/<ds>_cl of scripts/a12_make_mirror.py): the cluster copies are served
too (main, main_cl, nas40, nas40_cl, iex, iex_cl, chix, chix_cl; a copy that lost the race for the copy of record goes
last). Policies both copies hold as the same file (logs/A12_SHARED.json, checkpoint size and mtime unchanged in both)
have one set of episode and fill files: each one present in one copy is hard-linked into the other (eval_job and
fills_job skip policies whose outputs exist), and a job whose twin in the other copy is queued or running waits for it.

  python scripts/a12_replay_feeder.py [--dry-run]       (cheap: reads JSON files and squeue; run from n65 in a loop)
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

A = Path("/wd/users/s24124/BRACE_A12")
F = Path("/wd/users/s24124/BRACE_v2/full_implementation")
BASES = ["main", "nas40", "iex", "chix"]          # longest replay chunks first; each followed by its cluster copy
LISTS = ["evr", "fr"]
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


def base_of(ds):
    return ds[:-3] if ds.endswith("_cl") else ds


def twin(ds):
    return base_of(ds) if ds.endswith("_cl") else f"{ds}_cl"


def winner(base):
    """'dgx', 'cl' or None: the copy whose complete training reached the cluster first (scripts/a12_make_mirror.py)."""
    s, c = A / base / "logs" / "A12_TRAIN_SYNCED", A / f"{base}_cl" / "logs" / "A12_TRAIN_DONE"
    ts = s.stat().st_mtime if s.exists() else None
    tc = c.stat().st_mtime if c.exists() else None
    if ts is None and tc is None:
        return None
    if tc is None or (ts is not None and ts < tc):
        return "dgx"
    return "cl"


def roots():
    first, last = [], []
    for b in BASES:
        w = winner(b)
        for ds in (b, f"{b}_cl"):
            if not (A / ds).exists():
                continue
            lost = (w == "dgx" and ds.endswith("_cl")) or (w == "cl" and not ds.endswith("_cl"))
            (last if lost else first).append(ds)
    return first + last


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
    for c in list(cl.glob("eval_rp*.claim")) + list(cl.glob("a12fills_rp*.claim")):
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


def share_episodes(base):
    """Hard-link the episode files of the shared policies between BRACE_A12/<base> and <base>_cl (both directions)."""
    S, M = A / base, A / f"{base}_cl"
    p = M / "logs" / "A12_SHARED.json"
    if not p.exists():
        return 0
    shared = json.load(open(p))
    ok = set()
    for rid, (size, mtime) in shared.items():
        try:
            a, b = (S / "checkpoints" / "policies" / f"{rid}.pt").stat(), (M / "checkpoints" / "policies" / f"{rid}.pt").stat()
        except FileNotFoundError:
            continue
        if a.st_size == b.st_size == size and abs(a.st_mtime - mtime) < 1e-3 and abs(b.st_mtime - mtime) < 1e-3:
            ok.add(rid)
    n = 0
    sets = set()
    for R in (S, M):
        for kind in ("episodes", "a10_fills"):          # eval_job and fills_job outputs, one file per policy
            d = R / "results" / kind
            if d.exists():
                sets.update(f"{kind}/{x.name}" for x in d.iterdir() if x.is_dir())
    for s in sorted(sets):
        for src, dst in ((S, M), (M, S)):
            sd, dd = src / "results" / s, dst / "results" / s
            if not sd.exists():
                continue
            for f in sd.glob("*.parquet"):
                rid = f.name[:-8]
                if rid in ok and not (dd / f.name).exists():
                    if not DRY:
                        dd.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(f, dd / f.name)
                        except FileExistsError:
                            continue
                    n += 1
    if n:
        say(f"{base}: {n} episode files of shared policies linked between the two copies")
    return n


def ready_jobs(ds, emitted, twin_busy):
    R = A / ds
    tiers = {}
    for k, l in enumerate(("tA", "tB", "tC")):
        p = R / "logs" / f"jobs_a12_{l}.jsonl"
        for x in open(p):
            if x.strip():
                j = json.loads(x)
                t = j.get("tag", "")
                tiers[f"{j['method']}@{j.get('family', 'qrr')}{('_' + t) if t else ''}_s{j.get('seed', 0)}"] = k
    orig = A / f"{base_of(ds)}_orig" / "checkpoints" / "policies"

    def pol_ok(rid):
        if not done(R, "train", rid):
            return False
        if os.path.lexists(orig / f"{rid}.pt") and not (R / "checkpoints" / "policies" / f"{rid}.pt").exists():
            return False                       # a learned policy whose checkpoint is not on the cluster yet
        return True

    tier_ok = []
    for k in range(3):
        tier_ok.append(all(pol_ok(r) for r, t in tiers.items() if t == k))
    jobs = []
    for l in LISTS:
        p = R / "logs" / f"jobs_a12_{l}.jsonl"
        if p.exists():
            jobs += [json.loads(x) for x in open(p) if x.strip()]
    if not jobs:
        return [], "no evr list yet"
    T = A / twin(ds)
    out, unknown, waiting = [], set(), 0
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
        if ok and T.exists() and not done(T, "calls", rid) and \
                (rid in twin_busy or (T / "logs" / "claims" / f"{rid}.claim").exists()):
            waiting += 1                       # its twin runs in the other copy: the shared episodes come from there
            continue
        if ok:
            out.append(j)
    note = f"tiers done A/B/C {tier_ok}" + (f", {waiting} wait for their twin" if waiting else "") + \
           (f"; rids outside the training lists: {sorted(unknown)[:3]}" if unknown else "")
    return out, note


def main():
    st = json.load(open(STATE)) if STATE.exists() else {"emitted": {}, "batch": {}}
    used, live, njobs = my_jobs()
    order = roots()
    for ds in order:
        release_stale(A / ds, live)
    for b in BASES:
        if (A / f"{b}_cl").exists():
            share_episodes(b)
    free_slots = max(0, (CAP - used) // CPW)
    say(f"cap: {used}/{CAP} CPUs in use or pending ({njobs} jobs) -> room for {free_slots} replay processes")
    plan = []
    now = time.time()
    st.setdefault("emitted_at", {})
    for ds in order:
        em = set(st["emitted"].get(ds, []))
        # the twin's jobs released in the last 3 h (queued or starting; a running job also has a claim) or this cycle
        tw = {r for r, t in st["emitted_at"].get(twin(ds), {}).items() if now - t < 3 * 3600}
        tw |= {j["rid"] for d, take in plan if d == twin(ds) for j in take}
        rj, note = ready_jobs(ds, em, tw)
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
        st["emitted_at"].setdefault(ds, {}).update({j["rid"]: time.time() for j in take})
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
