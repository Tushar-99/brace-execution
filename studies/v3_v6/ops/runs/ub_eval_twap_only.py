"""Descriptive count (25 Dec 2026): TWAP alone on one draw into $UB_OUT (a scratch folder), for the share of TWAP's
market orders beyond the recorded book, which the reused IEX runs (V4C/V4B) did not log. Same code (ub_eval.main);
the run is also compared with the reused run (reproduction check). Not a benchmark run.

  UB_OUT=... python ub_eval_twap_only.py TASK DRAW
"""
import sys

import ub_eval

task, draw = sys.argv[1:3]
ub_eval.units = lambda t: [[ub_eval.BASE]]
ub_eval.main(task, "a14", draw, 0, 1, "core")
