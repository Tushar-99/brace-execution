"""v3: build_deep_lowmem must reproduce build_deep. Rebuilds QCOM (smallest) into a scratch dir and compares with the
stored roots/fresh_deep/deep_QCOM.npz byte for byte.   python test_deep_lowmem.py SCRATCH_DIR"""
import json
import sys
from pathlib import Path

import numpy as np


def main(scr):
    from fresh_build import DAYS_JSON, market_cfg
    from brace.v3.depth import build_deep_lowmem
    from deep_build import OUT, REG
    scr = Path(scr); scr.mkdir(parents=True, exist_ok=True)
    cfg = market_cfg(json.load(open(DAYS_JSON))["days"])
    r = build_deep_lowmem("QCOM", REG / "events_QCOM.parquet", cfg, scr)
    z = np.load(OUT / "deep_QCOM.npz")
    same = all(z[k].dtype == r[k].dtype and z[k].shape == r[k].shape and np.array_equal(z[k], np.asarray(r[k]))
               for k in ("dq", "dqp"))
    print("QCOM lowmem vs stored:", "IDENTICAL" if same else "DIFFERENT", r["gate"], flush=True)
    for k in ("dq", "dqp"):
        (scr / f".deep_QCOM.{k}.npy").unlink(missing_ok=True)
    sys.exit(0 if same else 3)


if __name__ == "__main__":
    main(sys.argv[1])
