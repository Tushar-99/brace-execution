"""v2 data step for one ticker: events + meta (per-day normalisation, brace.data.itch.process_asset).
Usage: BRACE_ROOT=<full_implementation> python -I scripts/v2_data_one.py TICKER"""
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brace.utils.common import DATA_PROC, load_config, save_json  # noqa: E402
from brace.data.itch import process_asset  # noqa: E402

tk = sys.argv[1]
cfg = load_config()
p, mp = DATA_PROC / f"events_{tk}.parquet", DATA_PROC / f"meta_{tk}.json"
if p.exists() and mp.exists():
    print(f"{tk}: cached"); sys.exit(0)
DATA_PROC.mkdir(parents=True, exist_ok=True)
r = process_asset(tk, cfg)
cols = [c for c in r["events"].columns if c != "grp"]
tmp = p.with_suffix(".tmp.parquet")
r["events"][cols].to_parquet(tmp, index=False)
tmp.replace(p)
save_json({"meta": asdict(r["meta"]), "stats": r["stats"]}, mp)
print(f"V2_DATA_DONE {tk} {r['stats']['n_events_qr']} QR events; train w {r['meta'].w}, aes {r['meta'].aes:.1f}")
