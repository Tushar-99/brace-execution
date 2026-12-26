"""Analyses -> metrics (results/metrics), figures (results/figures, paper/figures), tables
(results/tables, paper/tables) and a machine-readable summary (results/summary.json).
Everything is recomputed from stored episode records and run outputs."""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brace.utils.common import RESULTS, load_config, load_json, save_json  # noqa: E402


def main():
    cfg = load_config()
    from brace.exp import analysis as A
    from brace.exp import extras as X
    status = {}
    for name, fn in (("e04", A.e04), ("e05", A.e05_summary), ("e06", A.e06), ("e07", A.e07), ("e08", A.e08),
                     ("e09", A.e09), ("e10", A.e10), ("e11", A.e11), ("e12", A.e12), ("e13", A.e13), ("train_time", X.train_time)):
        try:
            r = fn()
            status[name] = "ok" if r is not None else "no data"
        except Exception:  # noqa: BLE001
            status[name] = "error: " + traceback.format_exc()[-600:]
    from brace.viz import figures, tables
    status["figures"] = figures.make_all()
    lim = load_json(RESULTS / "limitations.json") if (RESULTS / "limitations.json").exists() else None
    status["tables"] = tables.make_all(cfg, lim)
    save_json(status, RESULTS / "report_status.json")
    for k, v in status.items():
        print(k, v if not isinstance(v, dict) else {kk: vv[:60] for kk, vv in v.items()})


if __name__ == "__main__":
    main()
