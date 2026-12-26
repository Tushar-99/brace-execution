"""Completeness check of every BRACE download, day by day, up to a cutoff day (default: yesterday, UTC).
  python3 -I tools/download_check.py [--cutoff YYYY-MM-DD] [--json OUT.json]
For each series: days expected, days held, days the source itself does not have (confirmed now with an HTTP HEAD
request: 404 = not published), and days still to fetch (anything else). A series is complete when nothing is left
to fetch. Run on n65 (the only node with a fast internet link); the HEAD requests are made only for days not held.
Exit code 0 when every series is complete, 2 when the only incomplete series are blocked (the source refuses
access, e.g. IEX since 2026-11-17), 1 otherwise.
"""
import json
import os
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

B = "/wd/users/s24124/BRACE"
R = f"{B}/data/raw"


def head(url):
    """HTTP status of url (after redirects); a request that gets no answer is retried twice before giving up."""
    for _ in range(3):
        c = _head1(url)
        if c:
            return c
    return ""


def _head1(url):
    try:
        out = subprocess.run(["curl", "-sI", "-L", "--max-time", "30", url], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=40).stdout
        codes = [l.split()[1] for l in out.splitlines() if l.startswith("HTTP/") and len(l.split()) > 1]
        return codes[-1] if codes else ""
    except Exception:
        return ""


def gcs_meta(day):
    for _ in range(3):
        c = _gcs1(day)
        if c:
            return c
    return ""


def _gcs1(day):
    obj = f"data%2Ffeeds%2F{day}%2F{day}_IEXTP1_DPLS1.0.pcap.gz"
    try:
        response = subprocess.run(
            ["curl", "-s", "--max-time", "30", "-w", "\n%{http_code}",
             f"https://storage.googleapis.com/storage/v1/b/iex/o/{obj}?fields=size"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=40, check=True)
        body, code = response.stdout.rsplit("\n", 1)
        if code == "200" and int(json.loads(body)["size"]) <= 0:
            return ""
        return code
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return ""


# Full-day closures in the study period, including the special US equity
# closure on 2025-01-09. Early-close sessions still require a capture.
IEX_CLOSED = set("""
20241225 20250101 20250109 20250120 20250217 20250418 20250526 20250619
20250704 20250901 20251127 20251225 20260101 20260119 20260216 20260403
20260525 20260619 20260703 20260907 20261126 20261225
""".split())


def nonempty(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except FileNotFoundError:  # the filter may just have moved this file
        return False


def iex_inventory(exp, out, stage, probe):
    filtered = {d for d in exp if (out / f"{d}.done").is_file() and nonempty(out / f"{d}.bin.zst")}
    held = filtered | {d for d in exp if nonempty(stage / f"{d}.pcap.gz")}
    missing = sorted(set(exp) - held)
    closed = [d for d in missing if d in IEX_CLOSED]
    sessions = [(d, d) for d in missing if d not in IEX_CLOSED]
    ctrl = max(filtered, default=None)
    control_status = probe(ctrl) if sessions and ctrl else None
    # Entitlements can vary by object. An inaccessible control must never hide
    # a published session or imply that every pending session is inaccessible.
    with ThreadPoolExecutor(4) as pool:
        codes = dict(zip((d for d, _ in sessions), pool.map(probe, (d for d, _ in sessions))))
    gaps = [d for d, code in codes.items() if code == "404" and control_status == "200"]
    todo = sorted(set(codes) - set(gaps))
    denied = sorted(d for d in todo if codes[d] in ("401", "403"))
    verified = sorted(d for d in todo if codes[d] == "200")
    details = {"control_day": ctrl, "control_status": control_status, "http_status_by_day": codes,
               "fetchable_days": verified, "access_denied_days": denied, "blocked": bool(todo) and denied == todo}
    if denied:
        details["note"] = f"{len(verified)} captures accessible, {len(denied)} access-denied"
    return held, closed, gaps, todo, details


def days(a, b, weekdays=False):
    d = a
    while d <= b:
        if not weekdays or d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def classify(missing, urlf):
    """missing: list of (key, url). Returns (gaps at source, still to fetch)."""
    if not missing:
        return [], []
    with ThreadPoolExecutor(4) as ex:
        codes = list(ex.map(lambda m: urlf(m[1]), missing))
    gaps = [k for (k, _), c in zip(missing, codes) if c == "404"]
    todo = [k for (k, _), c in zip(missing, codes) if c != "404"]
    return gaps, todo


def okx_url(lv, inst, d):
    D = d.strftime("%Y%m%d"); p = "pro/L2" if d > date(2026, 8, 4) else "L2"
    return f"https://static.okx.com/cdn/okx/match/orderbook/{p}/{lv}/daily/{D}/{inst}-L2orderbook-{lv}-{d.isoformat()}.tar.gz"


def main():
    args = sys.argv[1:]
    cutoff = date.today() - timedelta(days=1)
    jout = None
    if "--cutoff" in args:
        cutoff = datetime.strptime(args[args.index("--cutoff") + 1], "%Y-%m-%d").date()
    if "--json" in args:
        jout = args[args.index("--json") + 1]
    res = {}

    def put(name, expected, held, gaps, todo):
        res[name] = {"expected": expected, "held": held, "gaps_at_source": len(gaps), "to_fetch": len(todo),
                     "to_fetch_days": sorted(todo), "gap_days": sorted(gaps), "complete": len(todo) == 0}

    exp = [d.strftime("%Y%m%d") for d in days(date(2024, 12, 9), cutoff, weekdays=True)]
    held, closed, gaps, todo, details = iex_inventory(
        exp, Path(B) / "data/iex/deepplus", Path(B) / "data/iex/stage", gcs_meta)
    put("iex_deepplus", len(exp), len(held), gaps + closed, todo)
    res["iex_deepplus"].update(closed_days=closed, confirmed_missing_files=gaps)
    res["iex_deepplus"].update(details)
    # OKX books
    for dirn, lv, sfx, first in (("okx", "400lv", "", date(2023, 1, 1)), ("okx_spot5000", "5000lv", "", date(2025, 10, 1)),
                                 ("okx_swap", "400lv", "-SWAP", date(2023, 1, 1)), ("okx_swap5000", "5000lv", "-SWAP", date(2025, 10, 1))):
        for s in ("BTC-USDT", "ETH-USDT", "SOL-USDT"):
            inst = s + sfx; ds = list(days(first, cutoff)); have = 0; miss = []
            for d in ds:
                f = f"{R}/{dirn}/{inst}/{inst}-L2orderbook-{lv}-{d.isoformat()}.tar.gz"
                if os.path.exists(f) and os.path.getsize(f) > 10000:
                    have += 1
                else:
                    miss.append((d.isoformat(), okx_url(lv, inst, d)))
            gaps, todo = classify(miss, head)
            put(f"{dirn}/{inst}", len(ds), have, gaps, todo)
    # OKX trades
    for s in ("BTC-USDT", "ETH-USDT", "SOL-USDT"):
        ds = list(days(date(2023, 1, 1), cutoff)); have = 0; miss = []
        for d in ds:
            f = f"{R}/okx_trades/{s}/{s}-trades-{d.isoformat()}.zip"
            if os.path.exists(f) and os.path.getsize(f) > 1000:
                have += 1
            else:
                miss.append((d.isoformat(), f"https://static.okx.com/cdn/okex/traderecords/trades/daily/{d.strftime('%Y%m%d')}/{s}-trades-{d.isoformat()}.zip"))
        gaps, todo = classify(miss, head)
        put(f"okx_trades/{s}", len(ds), have, gaps, todo)
    # Bybit perpetuals and spot: the expected days are the server's own listing
    for kind, sub, tpat in (("bybit", "linear", "{s}{d}.csv.gz"), ("bybit_spot", "spot", "{s}_{d}.csv.gz")):
        for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
            import re
            listed = []
            for _ in range(3):   # the listing sometimes does not answer; retry before calling it a failure
                try:
                    html = subprocess.run(["curl", "-s", "--max-time", "60", f"https://quote-saver.bycsi.com/orderbook/{sub}/{s}/"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=70).stdout
                except Exception:
                    html = ""
                listed = sorted(set(re.findall(rf"(20\d\d-\d\d-\d\d)_{s}_ob\d+\.data\.zip", html)))
                if listed:
                    break
            listed = [d for d in listed if d <= cutoff.isoformat()]
            if not listed:
                res[f"{kind}/{s}"] = {"expected": None, "held": None, "to_fetch": 1, "complete": False, "note": "server listing failed; retry"}
                continue
            have = 0; todo = []
            names = set(os.listdir(f"{R}/{kind}/orderbook/{s}")) if os.path.isdir(f"{R}/{kind}/orderbook/{s}") else set()
            tnames = set(os.listdir(f"{R}/{kind}/trades/{s}")) if os.path.isdir(f"{R}/{kind}/trades/{s}") else set()
            for d in listed:
                okb = any(n.startswith(f"{d}_{s}_ob") and n.endswith(".zip") for n in names)
                okt = tpat.format(s=s, d=d) in tnames
                if okb and okt:
                    have += 1
                else:
                    todo.append(d + ("" if okb else " book") + ("" if okt else " trades"))
            put(f"{kind}/{s}", len(listed), have, [], todo)
    # Binance depth bands: a day without a published checksum is a gap at Binance
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        ver = set(open(f"{R}/binance/bookDepth/{s}/_verified.txt").read().split()) if os.path.exists(f"{R}/binance/bookDepth/{s}/_verified.txt") else set()
        ds = list(days(date(2023, 1, 1), cutoff)); miss = []
        for d in ds:
            n = f"{s}-bookDepth-{d.isoformat()}.zip"
            if n not in ver:
                miss.append((d.isoformat(), f"https://data.binance.vision/data/futures/um/daily/bookDepth/{s}/{n}.CHECKSUM"))
        gaps, todo = classify(miss, head)
        put(f"binance_depth/{s}", len(ds), len(ds) - len(miss), gaps, todo)
    # Tardis and Hugging Face: completion markers written by their downloaders
    res["tardis_coinbase"] = {"complete": os.path.exists(f"{R}/tardis/_complete"), "held": len(set(open(f"{R}/tardis/_verified.txt").read().split())), "expected": 490}
    # Tardis, more venues (scripts/download_tardis_more.sh): expected files listed by the downloader; a file Tardis
    # reports as not existing (code 140) is a gap at the source. The free tier allows ~35 GB a day, so this takes weeks.
    tm = f"{R}/tardis_more"
    if os.path.exists(f"{tm}/_expected.txt"):
        rd = lambda n: set(open(f"{tm}/{n}").read().split()) if os.path.exists(f"{tm}/{n}") else set()
        expf, ver, una = open(f"{tm}/_expected.txt").read().split(), rd("_verified.txt"), rd("_unavailable.txt")
        lim = int(open(f"{tm}/_limit_until").read().strip() or 0) if os.path.exists(f"{tm}/_limit_until") else 0
        for e in sorted({x.split("_")[0] for x in expf}):
            ef = [x for x in expf if x.startswith(e + "_")]
            put(f"tardis_more/{e}", len(ef), sum(x in ver for x in ef), [x for x in ef if x in una], [x for x in ef if x not in ver and x not in una])
            if res[f"tardis_more/{e}"]["to_fetch"] and lim > time.time():
                res[f"tardis_more/{e}"]["note"] = "free daily limit reached; resumes " + time.strftime("%F %H:%M", time.localtime(lim))
    for d in sorted(os.listdir(f"{R}/hf")):
        res[f"hf/{d}"] = {"complete": os.path.exists(f"{R}/hf/{d}/_complete")}
    allc = all(v.get("complete") for v in res.values())
    blocked = sorted(k for k, v in res.items() if v.get("blocked") and not v.get("complete"))
    rest = all(v.get("complete") for k, v in res.items() if k not in blocked)
    out = {"cutoff": cutoff.isoformat(), "checked_at": subprocess.run(["date", "+%F %T"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True).stdout.strip(),
           "all_complete": allc, "blocked": blocked, "all_complete_except_blocked": rest, "series": res}
    if jout:
        with tempfile.NamedTemporaryFile(mode="w", dir=Path(jout).parent, delete=False) as f:
            json.dump(out, f, indent=1)
        os.replace(f.name, jout)
    for k, v in res.items():
        tf = v.get("to_fetch", 0 if v.get("complete") else 1)
        print(f"{'OK  ' if v.get('complete') else 'TODO'} {k:28s} held {v.get('held')}/{v.get('expected')}  gaps-at-source {v.get('gaps_at_source', 0)}  to-fetch {tf}"
              + (f"  e.g. {', '.join(v.get('to_fetch_days', [])[:5])}" if tf and v.get('to_fetch_days') else "") + (f"  {v['note']}" if v.get("note") else ""))
    if allc:
        print("ALL COMPLETE up to", cutoff); sys.exit(0)
    if blocked and rest:   # exit 2: everything else is complete; the blocked series wait for the source to allow access
        print("COMPLETE EXCEPT", ", ".join(blocked), "(source refusing access) up to", cutoff); sys.exit(2)
    print("NOT COMPLETE up to", cutoff)
    sys.exit(1)


if __name__ == "__main__":
    main()
