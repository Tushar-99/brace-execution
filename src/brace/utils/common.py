"""Shared utilities: config loading, hashing, seeding, logging, IO, run registry.

Every artefact written by the pipeline carries the config hash, the data hash and
(when available) the code version, so that results can be traced to their inputs
(PDF Section 7.5).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# BRACE_ROOT selects a separate study root (its own configs/, data/, results/, checkpoints/, logs/) that shares this
# code, e.g. the Nasdaq 2025 study in ../BRACE_N25; unset = the original study in this repository.
CODE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ["BRACE_ROOT"]).resolve() if os.environ.get("BRACE_ROOT") else CODE_ROOT
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
LOGS = ROOT / "logs"
# device of the evaluation jobs that honour it (A9 replay on cluster CPU nodes: BRACE_DEVICE=cpu); default cuda
DEVICE = os.environ.get("BRACE_DEVICE", "cuda")
CONFIGS = ROOT / "configs"

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplcache"))


# ----------------------------------------------------------------------------- config
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(*names: str, overrides: dict | None = None) -> dict:
    """Load configs/base.yaml then each named file in order, then overrides."""
    cfg: dict = {}
    for n in ("base",) + tuple(names):
        p = CONFIGS / (n if n.endswith(".yaml") else f"{n}.yaml")
        if p.exists():
            with open(p) as f:
                cfg = deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def config_hash(obj: Any, n: int = 12) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def file_hash(path: str | Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def code_version() -> str:
    # 2026-11-27 (review A13, provenance fix): the code lives under CODE_ROOT, not under the results root ROOT
    # (BRACE_ROOT). Hashing ROOT/src gave the SHA-256 of nothing ("src-e3b0c44298") for every run whose results root
    # was not the code folder (all v2 / A11 / A12 training records). A dirty working tree is marked "+dirty".
    try:
        out = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            st = subprocess.run(["git", "-C", str(CODE_ROOT), "status", "--porcelain", "--", "src"],
                                capture_output=True, text=True, timeout=5)
            return out.stdout.strip() + ("+dirty" if st.returncode == 0 and st.stdout.strip() else "")
    except Exception:
        pass
    # fall back to a hash of the source tree
    h = hashlib.sha256()
    for p in sorted((CODE_ROOT / "src").rglob("*.py")):
        h.update(p.read_bytes())
    return "src-" + h.hexdigest()[:10]


# ----------------------------------------------------------------------------- seeding
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def seed_streams(seed: int) -> dict:
    """Separate random streams for calibration / training / evaluation (PDF 5F.2)."""
    ss = np.random.SeedSequence(seed)
    calib, train, evals = ss.spawn(3)
    return {"calib": int(calib.generate_state(1)[0]),
            "train": int(train.generate_state(1)[0]),
            "eval": int(evals.generate_state(1)[0])}


# ----------------------------------------------------------------------------- logging
def get_logger(name: str, logfile: str | Path | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False
    return log


# ----------------------------------------------------------------------------- IO
def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0


def hardware_info() -> dict:
    info = {"hostname": os.uname().nodename, "cpus": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return info


def run_record(exp: str, run_id: str, cfg: dict, status: str, extra: dict | None = None) -> dict:
    """Write/update a per-run record in results/runs/<exp>/<run_id>.json (registry)."""
    rec = {"experiment": exp, "run_id": run_id, "status": status,
           "config_hash": config_hash(cfg), "code_version": code_version(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hardware_info()}
    if extra:
        rec.update(extra)
    save_json(rec, RESULTS / "runs" / exp / f"{run_id}.json")
    return rec


def run_done(exp: str, run_id: str) -> bool:
    p = RESULTS / "runs" / exp / f"{run_id}.json"
    if not p.exists():
        return False
    try:
        return load_json(p).get("status") == "done"
    except Exception:
        return False
