import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "tools/itch_to_lobster.py"
spec = importlib.util.spec_from_file_location("itch_to_lobster", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_symbol_subset_retains_original_symbol_id_and_epoch_time(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    midnight = int(datetime(2026, 11, 17, tzinfo=ZoneInfo("America/New_York")).timestamp()) * 10**9
    records = np.zeros(4, dtype=module.REC)
    records["sym"] = [0, 1, 1, 1]
    records["side"] = [ord("B"), ord("B"), ord("S"), ord("B")]
    records["type"] = [ord("A"), ord("A"), ord("A"), ord("E")]
    records["price"] = [900, 1000, 1100, 1000]
    records["ts"] = midnight + module.T0 + np.arange(4, dtype=np.uint64) * 10**9
    records["ref"] = [3, 4, 5, 4]
    records["shares"] = [1, 15, 8, 5]
    raw = tmp_path / "input.bin"
    records.tofile(raw)
    subprocess.run([sys.executable, "-I", str(SCRIPT), "--epoch", "--only", "TWO", str(raw),
                    "2026-11-17", str(tmp_path), "ONE", "TWO"], check=True)
    assert not (tmp_path / "ONE_2026-11-17_lob10.npz").exists()
    with np.load(tmp_path / "TWO_2026-11-17_lob10.npz") as z:
        assert z["size"].tolist() == [15, 8, 5]
        assert z["time"].tolist() == [34201., 34202., 34203.]
        assert z["ob"][-1, :4].tolist() == [1100, 8, 1000, 10]
