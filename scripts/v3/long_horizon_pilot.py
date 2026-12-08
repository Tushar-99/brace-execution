"""Exploratory QR PPO retraining on 30/60 minute draws. Run in a separate study root."""
import argparse
import os
import time

import torch

from brace.exp.methods import train_method
from brace.utils.common import CKPT, DATA_PROC, RESULTS, file_hash, load_config, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cfg = load_config(overrides={"execution": {"horizons_min": [30, 60]},
                                 "policy": {"n_envs": 256, "iterations": 5}})
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    rid = train_method(cfg, "stack", "qr", args.seed, tag="longpilot", dev="cuda")
    torch.cuda.synchronize()
    save_json({"run_id": rid, "seed": args.seed, "wall_seconds": time.monotonic() - start,
               "gpu": torch.cuda.get_device_name(), "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "n_envs": 256, "iterations": 5,
               "horizons_minutes": [30, 60], "torch": torch.__version__,
               "prior_sha256": file_hash(CKPT / "prior.pt", 64),
               "params_sha256": file_hash(DATA_PROC / "sim_params_train.pt", 64)},
              RESULTS / "runs" / "longpilot" / f"s{args.seed}.json")


if __name__ == "__main__":
    main()
