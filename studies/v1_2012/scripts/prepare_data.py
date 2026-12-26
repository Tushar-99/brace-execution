"""Step 1 of the pipeline: LOBSTER -> QR event parquet + asset meta (data/processed)."""
import sys, time
sys.path.insert(0, "src")
from brace.utils.common import load_config
from brace.data.lobster import build_all
if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config()
    build_all(cfg)
    print(f"done in {time.time()-t0:.1f}s")
