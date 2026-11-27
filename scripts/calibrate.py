"""Step 2 of the pipeline: calibrate every simulator family (train split), plus test-period and
high-volatility evaluation simulators. Usage: python scripts/calibrate.py [train test hivol]"""
import sys
sys.path.insert(0, "src")
from brace.utils.common import load_config
from brace.calib.pipeline import run
if __name__ == "__main__":
    parts = tuple(sys.argv[1:]) or ("train", "test", "hivol")
    run(load_config(), parts=parts)
