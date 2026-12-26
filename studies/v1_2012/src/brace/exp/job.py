"""Run one job (JSON spec) in an isolated process: python -m brace.exp.job '<json>'."""
import os

# each job is GPU-bound; cap CPU threads so 4 concurrent jobs do not oversubscribe 12 cores
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

import torch  # noqa: E402

torch.set_num_threads(2)

from brace.utils.common import load_config, run_done, run_record


def main(spec: dict):
    cfg = load_config(*spec.get("configs", []), overrides=spec.get("cfg_overrides"))
    if spec["kind"] == "train":
        from brace.exp.methods import train_method
        return train_method(cfg, spec["method"], spec.get("family", "qrr"), spec.get("seed", 0),
                            spec.get("overrides"), spec.get("tag", ""), params=spec.get("params", "train"))
    mod = importlib.import_module(spec["module"])
    return getattr(mod, spec["fn"])(cfg, **spec.get("kwargs", {}))


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    try:
        main(spec)
        # a call job's function records itself under its own name (e.g. eval_e4_x0), which can differ from the job id
        # in the list (eval2_e4_0); record the job id too, so runners and their barriers see the job as finished
        if spec.get("kind") != "train" and spec.get("rid") and not run_done("calls", spec["rid"]):
            run_record("calls", spec["rid"], {}, "done", {"spec": spec})
    except Exception:
        traceback.print_exc()
        rid = spec.get("rid", "unknown")
        run_record("failed", rid, {}, "failed", {"spec": spec, "error": traceback.format_exc()[-3000:]})
        sys.exit(1)
