"""Inventory of every BRACE data source, read from the files themselves: number of files, first and last day, size,
and (where the downloader or tools/data_integrity.sh recorded it) how many files are verified.
  python -I tools/data_inventory.py OUT.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path("/wd/users/s24124/BRACE/data")
DATE = re.compile(r"(20\d\d)-?(\d\d)-?(\d\d)")
MDY = re.compile(r"^(\d\d)(\d\d)(20\d\d)")          # Nasdaq 2019-2020 and CHI-X names: MMDDYYYY
SMDY = re.compile(r"^S(\d\d)(\d\d)(\d\d)-v50")      # Nasdaq S121225-v50: MMDDYY


def day_of(name):
    m = SMDY.match(name)
    if m:
        return f"20{m.group(3)}-{m.group(1)}-{m.group(2)}"
    m = MDY.match(name)
    if m:
        return f"{m.group(3)}-{m.group(1)}-{m.group(2)}"
    m = DATE.search(name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if name.startswith("itch50_05_15"):
        return "2026-05-15"
    if name.startswith("itch50_05_18"):
        return "2026-05-18"
    return None


def integrity():
    ok = {}
    for f in (ROOT.parent / "logs" / "data_integrity").glob("*.tsv"):
        for line in f.read_text().splitlines():
            st, size, path = line.split("\t")
            ok[path] = (st, int(size))
    return ok


def scan(path, pattern, group_by_parent=False):
    files = [p for p in Path(path).glob(pattern) if p.is_file() and not p.name.startswith("_")]
    out = {}
    for p in files:
        key = p.parent.name if group_by_parent else "all"
        out.setdefault(key, []).append(p)
    return out


def summarise(files, ok):
    days = sorted(d for d in (day_of(p.name) for p in files) if d)
    real = [p for p in files if p.stat().st_size >= 10000]
    tested = [p for p in real if str(p) in ok]
    good = [p for p in tested if ok[str(p)][0] == "OK" and ok[str(p)][1] == p.stat().st_size]
    return {"files": len(files), "files_over_10kB": len(real), "days": len(set(days)), "first": days[0] if days else None,
            "last": days[-1] if days else None, "GB": round(sum(p.stat().st_size for p in files) / 1e9, 2),
            "integrity_tested": len(tested), "integrity_ok": len(good)}


def main():
    ok = integrity()
    inv = {}
    specs = {
        "nasdaq_itch": (ROOT / "itch/raw", "*.gz", False),
        "nasdaq_bx_itch": (ROOT / "itch/raw_bx", "*.gz", False),
        "nasdaq_psx_itch": (ROOT / "itch/raw_psx", "*.gz", False),
        "chix_canada": (ROOT / "raw/chix", "*.chixmd.gz", False),
        "iex_deepplus_filtered": (ROOT / "iex/deepplus", "*.bin.zst", False),
        "bybit_perp_book": (ROOT / "raw/bybit/orderbook", "*/*.zip", True),
        "bybit_perp_trades": (ROOT / "raw/bybit/trades", "*/*.csv.gz", True),
        "bybit_spot_book": (ROOT / "raw/bybit_spot/orderbook", "*/*.zip", True),
        "bybit_spot_trades": (ROOT / "raw/bybit_spot/trades", "*/*.csv.gz", True),
        "okx_spot_book_400": (ROOT / "raw/okx", "*/*.tar.gz", True),
        "okx_spot_trades": (ROOT / "raw/okx_trades", "*/*.zip", True),
        "okx_spot_book_5000": (ROOT / "raw/okx_spot5000", "*/*.tar.gz", True),
        "okx_swap_book_400": (ROOT / "raw/okx_swap", "*/*.tar.gz", True),
        "okx_swap_book_5000": (ROOT / "raw/okx_swap5000", "*/*.tar.gz", True),
        "binance_futures_bookdepth": (ROOT / "raw/binance/bookDepth", "*/*.zip", True),
        "lobster_sample": (ROOT / "raw/lobster", "**/*", False),
    }
    for name, (path, pat, by) in specs.items():
        if not Path(path).exists():
            inv[name] = {"missing": True}
            continue
        groups = scan(path, pat, by)
        inv[name] = {k: summarise(v, ok) for k, v in sorted(groups.items())}
    # Tardis: verified list is the authority (files that pass gzip -t)
    t = ROOT / "raw/tardis"
    ver = set((t / "_verified.txt").read_text().split()) if (t / "_verified.txt").exists() else set()
    tv = {}
    for kind in ("incremental_book_L2", "trades"):
        for sym in ("BTC-USD", "ETH-USD", "SOL-USD"):
            fs = [p for p in t.glob(f"coinbase_{kind}_*_{sym}.csv.gz") if p.name in ver]
            days = sorted(day_of(p.name) for p in fs)
            tv[f"{kind}/{sym}"] = {"verified_files": len(fs), "first": days[0] if days else None, "last": days[-1] if days else None,
                                   "GB": round(sum(p.stat().st_size for p in fs) / 1e9, 2)}
    tv["verified_total"] = len(ver)
    inv["tardis_coinbase"] = tv
    hf = ROOT / "raw/hf"
    inv["huggingface"] = {p.name: {"complete": (p / "_complete").exists(),
                                   "GB": round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 2)}
                          for p in sorted(hf.iterdir())} if hf.exists() else {}
    conv = {}
    for name, d in (("nasdaq", "itch/lobster"), ("bx", "itch_bx/lobster"), ("psx", "itch_psx/lobster"), ("chix", "chix/lobster"), ("iex", "iex/lobster")):
        fs = list((ROOT / d).glob("*_lob10.npz"))
        conv[name] = {"stock_days": len(fs), "symbols": len({f.name.split("_")[0] for f in fs}), "days": len({f.name.split("_")[1] for f in fs})}
    inv["converted_books"] = conv
    Path(sys.argv[1]).write_text(json.dumps(inv, indent=1))
    print(json.dumps(conv), "\ntardis verified", tv["verified_total"])


if __name__ == "__main__":
    main()
