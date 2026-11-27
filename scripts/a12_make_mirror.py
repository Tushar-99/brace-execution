"""A12 cluster copies (2026-11-21; the DGX login node refuses connections since 10:52, so nothing the DGX jobs did
after the 10:42 pull can reach the cluster): BRACE_A12/<ds>_cl starts as a copy of the cluster root BRACE_A12/<ds> as it
is now - config, data links, calibration, every DGX output pulled before the outage (training records, policies,
fits) and the cluster replays - and the rest of A12 then runs on cluster GPUs (scripts/a12_gpu_worker.sbatch) and CPUs
(scripts/a12_replay_feeder.py), with the same code, lists, settings and seeds.

Left out: claims, runner logs, the watcher's markers and the resume states of trainings that were not finished (those
are trained again from the start). logs/A12_SHARED.json lists the policies both copies hold as the same file (done
in the source now; size and mtime of the checkpoint): an episode file of such a policy is valid in both copies.

Copy of record per root (decided now, before any result of either copy): the copy whose complete training (tA, tB, tC)
is on the cluster first - the DGX copy at BRACE_A12/<ds>/logs/A12_TRAIN_SYNCED, the cluster copy at
BRACE_A12/<ds>_cl/logs/A12_TRAIN_DONE (mtimes). The other copy is a reproducibility check.

  python scripts/a12_make_mirror.py main iex chix nas40
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

A = Path("/wd/users/s24124/BRACE_A12")


def done(R, exp, rid):
    try:
        return json.load(open(R / "results" / "runs" / exp / f"{rid}.json")).get("status") == "done"
    except Exception:
        return False


def make(ds):
    src, dst = A / ds, A / f"{ds}_cl"
    if dst.exists():
        print(f"{dst} exists, left as it is")
        return
    tmp = A / f".{ds}_cl.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)

    def ignore(d, names):
        d = Path(d)
        rel = d.relative_to(src).as_posix()
        out = set()
        for n in names:
            if n.endswith((".tmp", ".tmp.parquet")) or (n.startswith(".") and n.endswith(".npz")):
                out.add(n)
        if rel == "logs":
            out |= {n for n in names if n in ("claims", "jobs") or n.endswith(".out")
                    or n in ("A12_PUSHED", "A12_TRAIN_SYNCED", "A12_TRAIN_DONE", "A12_DGX_DONE")}
        if rel == "checkpoints/runs":                  # resume states of unfinished trainings
            out |= {n for n in names if not done(src, "train", n)}
        return out

    shutil.copytree(src, tmp, symlinks=True, ignore=ignore)
    shared = {}
    pol = tmp / "checkpoints" / "policies"
    for p in sorted(pol.glob("*.pt")):
        rid = p.name[:-3]
        if p.is_symlink() or not done(src, "train", rid):
            if not p.is_symlink():
                p.unlink()                             # a policy file without its record: trained again
            continue
        s = (src / "checkpoints" / "policies" / p.name).stat()
        shared[rid] = [s.st_size, s.st_mtime]
    L = tmp / "logs"
    for l in ("evr", "fr"):                            # gate of the CPU lists: this copy's own training
        if (L / f"jobs_a12_{l}.jsonl").exists() or (L / f"jobs_a12_{l}.jsonl.wait").exists():
            (L / f"jobs_a12_{l}.jsonl.wait").write_text(str(dst / "logs" / "A12_TRAIN_DONE") + "\n")
    json.dump(shared, open(L / "A12_SHARED.json", "w"), indent=0)
    (L / "A12_MIRROR_OF").write_text(f"{src} copied {time.strftime('%F %T')}; {len(shared)} shared policies\n")
    os.rename(tmp, dst)
    print(f"{dst}: {len(shared)} shared policies")


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        make(ds)
