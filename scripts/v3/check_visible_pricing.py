"""Compare the post-hoc visible-walk audit against the original G2 gate."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brace.replay.pairing import same_draws
from brace.utils.common import save_json
from ptests import E5, OUT


def main():
    directory = OUT / "G2_audit/rp_fresh/h0_registered_visible"
    policies = ["run:twap@qrr_s0"] + [f"run:stack@qr_s{i}" for i in range(10)]
    results = {}
    for name in policies:
        audit = pd.read_parquet(directory / f"{name}.parquet")
        original = pd.read_parquet(E5 / f"{name}.parquet")
        if (len(audit) != 4096 or not same_draws(audit, original)
                or not audit.visible_pricing.eq("registered_walk").all()):
            raise ValueError(f"Unpaired or wrong-mode replay for {name}")
        shallow = ~audit.deep_any.to_numpy(dtype=bool)
        delta = np.abs(audit.is_hs.to_numpy(dtype=float) - original.is_hs.to_numpy(dtype=float))[shallow]
        if not len(delta) or not np.isfinite(delta).all():
            raise ValueError(f"Invalid shallow costs for {name}")
        results[name] = {"shallow_orders": len(delta), "max_abs_diff_hs": float(delta.max()),
                         "outside_tolerance": int((delta > 1e-4).sum())}
    summary = {"mode": "post-hoc registered visible walk", "tolerance_hs": 1e-4, "policies": results,
               "pass": all(r["outside_tolerance"] == 0 for r in results.values())}
    save_json(summary, OUT / "G2_audit/visible_pricing.json")
    print(json.dumps(summary, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
