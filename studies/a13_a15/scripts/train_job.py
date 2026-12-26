"""A13 training (PLAN.md E3, E6) on the cluster GPUs, in the separate root review_A13/roots/train.

  python train_job.py ARM SEED
ARM: brace_hw (the study's BRACE adversary), brace_rand (fixed random direction with the norm path of the stored
brace seed), stackqrr_hw (same policy on QR-R, no adversary), stack_hw (PPO on QR, default 20 iterations),
stack_b10 (PPO on QR, 200 iterations). The study's config, budgets and prior; nothing else changes.
"""
import json
import os
import sys
from pathlib import Path

import torch

F = Path("/wd/users/s24124/BRACE_v2/full_implementation")

ARMS = {"brace_hw": ("brace", "qrr", "hw", None), "brace_rand": ("brace", "qrr", "rand", None),
        "stackqrr_hw": ("stack", "qrr", "hw", None), "stack_hw": ("stack", "qr", "hw", None),
        "stack_b10": ("stack", "qr", "b10", {"iterations": 200})}


def random_update_factory(seed: int):
    """Adversary.update replacement: Phi_t = n_t R (R unit Frobenius norm, Gaussian, seed 13000 + s; n_t = the norm of
    the stored brace seed's Phi after its t-th update). No gradients, no constraints: only the size is matched."""
    hdir = Path(os.environ.get("A13_HIST_DIR", str(F / "results" / "runs" / "train_hist")))
    hist = json.load(open(hdir / f"brace@qrr_s{seed}.json"))["history"]
    norms, last = [], None
    for r in hist:
        n = r.get("adv_phi_norm")
        if n is not None and n != last:
            norms.append(float(n))
            last = n
    g = torch.Generator().manual_seed(13000 + seed)

    def update(self, policy, it=None):
        if not hasattr(self, "_R"):
            R = torch.randn(tuple(self.Phi.shape), generator=g)
            self._R = (R / R.norm()).to(self.Phi.device)
        self.t += 1
        n = norms[min(self.t, len(norms)) - 1]
        self.Phi.copy_(n * self._R)
        self.last_stats = {"adv_phi_norm": float(self.Phi.norm()), "adv_random": 1.0, "adv_norm_target": n}
        return self.last_stats

    print(f"brace_rand seed {seed}: norm path {norms}", flush=True)
    return update


def main(arm: str, seed: int):
    method, family, tag, ov = ARMS[arm]
    if arm == "brace_rand":
        import brace.adv.adversary as A
        A.Adversary.update = random_update_factory(seed)
    from brace.exp.methods import train_method
    from brace.utils.common import code_version, load_config
    cfg = load_config()
    print(f"{arm} seed {seed}: method={method} family={family} tag={tag} overrides={ov} code={code_version()}",
          flush=True)
    rid = train_method(cfg, method, family, seed, ov, tag)
    print(f"TRAINED {rid}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
