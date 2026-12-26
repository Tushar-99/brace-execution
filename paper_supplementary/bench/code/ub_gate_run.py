"""PLAN_V6 amendment 5, gate G3c: run named benchmark units (same code as ub_eval.py) into OUT_DIR, on CPU or GPU
($BRACE_DEVICE), for comparison with the other device.

  python ub_gate_run.py OUT_DIR TASK SETTING DRAW NAME [NAME ...]   (a cloneG:/clone: name needs its base run first)
"""
import os
import sys

import ub_eval

if __name__ == "__main__":
    out, task, setting, draw, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
    os.environ["UB_OUT"] = out
    ub_eval.units = lambda tier: [names]
    ub_eval.main(task, setting, draw, 0, 1, "custom")
