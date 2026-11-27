"""Amendment A12 (configs/v2_prereg.yaml): write the study roots under /wd/users/s24124/BRACE_A12 (brace.exp.a12).

  <ds>       fill-calibrated root: configs = the source's with v2.a12_role fill, v2.a12_fill_eta fill_eta.json,
             v2.a12_source; data/processed = links to every file of the source's (its own fill_eta.json is written by
             the calibration); checkpoints: links to the source's data-derived files (mdqr_ensemble.pt, val_cache_*.pt),
             own prior.pt (refit); results: links to the source's replay windows, everything else its own
  <ds>_orig  configs = the source's with v2.a12_role orig; links to the source's data, replay windows, kappa range,
             behaviour prior and the 266 policies of A11's 64 methods (same run ids)
Nothing is written into a source root. Usage (from full_implementation): python -I scripts/a12_make_roots.py
"""
import os
import subprocess
import sys
from pathlib import Path

import yaml

F = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F / "src"))
A12 = Path("/wd/users/s24124/BRACE_A12")
SOURCES = {"main": F, "iex": Path("/wd/users/s24124/BRACE_A11/iex"), "chix": Path("/wd/users/s24124/BRACE_A11/chix"),
           "nas40": Path("/wd/users/s24124/BRACE_A11/nas40")}
PY = "/wd/users/s24124/BRACE/.venv/bin/python"


def link(src: Path, dst: Path):
    if dst.is_symlink() or dst.exists():
        assert dst.is_symlink() and os.readlink(dst) == str(src), f"{dst} exists and is not the link to {src}"
        return
    dst.symlink_to(src)


def rids():
    out = subprocess.run([PY, "-c", "from brace.exp.a11 import all_rids; print('\\n'.join(all_rids()))"],
                         env={**os.environ, "PYTHONPATH": str(F / "src"), "BRACE_ROOT": str(F)},
                         capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == 266, len(out)
    return out


def make(ds: str, src: Path, role: str, R_ids):
    R = A12 / (ds if role == "fill" else f"{ds}_orig")
    for d in ("configs", "data/processed", "results/replay_windows", "results/prior", "checkpoints/policies", "logs"):
        (R / d).mkdir(parents=True, exist_ok=True)
    for f in (src / "configs").iterdir():
        if f.is_file():
            txt = f.read_text()
            if f.name == "base.yaml":
                c = yaml.safe_load(txt)
                c.setdefault("v2", {})
                c["v2"]["a12_role"] = role
                c["v2"]["a12_source"] = str(src)
                if role == "fill":
                    c["v2"]["a12_fill_eta"] = "fill_eta.json"
                txt = ("# Amendment A12 study root (configs/v2_prereg.yaml): the source study's config with the a12_* fields "
                       "added under v2\n" + yaml.safe_dump(c, sort_keys=False))
            (R / "configs" / f.name).write_text(txt)
    for f in sorted((src / "data" / "processed").iterdir()):
        if f.name.startswith(".") or f.name == "fill_eta.json":
            continue
        link(f, R / "data" / "processed" / f.name)
    for f in sorted((src / "results" / "replay_windows").glob("rp_*_2048.npz")):
        link(f, R / "results" / "replay_windows" / f.name)
    for f in ["mdqr_ensemble.pt"] + [p.name for p in (src / "checkpoints").glob("val_cache_*.pt")]:
        link(src / "checkpoints" / f, R / "checkpoints" / f)
    if role == "orig":
        link(src / "checkpoints" / "prior.pt", R / "checkpoints" / "prior.pt")
        link(src / "results" / "prior" / "kappa_range.json", R / "results" / "prior" / "kappa_range.json")
        miss = 0
        for r in R_ids:
            p = src / "checkpoints" / "policies" / f"{r}.pt"
            if not p.exists():
                miss += 1
                print("missing policy", ds, r)
                continue
            link(p.resolve(), R / "checkpoints" / "policies" / f"{r}.pt")
        assert miss == 0, f"{ds}: {miss} policies missing"
    cmd = "lists_pre" if role == "fill" else "lists_orig"
    out = subprocess.run([PY, "-u", "-m", "brace.exp.a12", cmd], cwd=F,
                         env={**os.environ, "PYTHONPATH": str(F / "src"), "BRACE_ROOT": str(R)},
                         capture_output=True, text=True)
    print(f"{R}: {' '.join(l for l in out.stdout.split(chr(10)) if l and not l.startswith('[')) }", out.stderr[-600:]
          if out.returncode else "")
    assert out.returncode == 0


if __name__ == "__main__":
    R_ids = rids()
    for ds, src in SOURCES.items():
        assert (src / "results" / "prior" / "kappa_range.json").exists(), src
        for role in ("fill", "orig"):
            make(ds, src, role, R_ids)
