"""Build the data atlas report's tables (one JSON file per table, {rows, meta}) from the atlas outputs:
  python -I tools/atlas_tables.py OUTDIR
Inputs (data/atlas): equities_nasdaq.csv, equities_venues.csv, equities_iex.csv (if present), crypto.csv (merged parts),
inventory.json (tools/data_inventory.py), report/sources_survey.csv (written by hand from the data survey),
../logs/data_integrity/*.tsv, and BRACE_N25's Table 15b (limit-order results on the fresh stocks).
Each table's meta holds this script's own text, so anyone can see and rerun how a number was made.
Medians skip missing values. FB rows after 2022 are dropped (after the META rename the symbol is another security).
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

A = Path("/wd/users/s24124/BRACE/data/atlas")
CODE = Path(__file__).read_text()


def fl(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def med(rows, k):
    xs = [v for v in (fl(r.get(k)) for r in rows) if v is not None]
    return round(st.median(xs), 6) if xs else None


def load(p):
    p = A / p
    if not p.exists():
        return []
    rows = [r for r in csv.DictReader(open(p)) if not r.get("error")]
    return [r for r in rows if not (r.get("symbol") == "FB" and r.get("date", "") > "2022")]


def write(out, name, rows, inputs, note=""):
    meta = [{"label": "atlas_tables.py", "value": CODE, "type": "code", "lang": "python"}, {"label": "Inputs", "value": inputs}]
    if note:
        meta.append({"label": "Note", "value": note})
    (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=0))
    print(name, len(rows))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    nas, ven, iex = load("equities_nasdaq.csv"), load("equities_venues.csv"), load("equities_iex.csv")
    eq = nas + ven + iex
    names = {"nasdaq": "Nasdaq", "bx": "Nasdaq BX", "psx": "Nasdaq PSX", "chix": "CHI-X Canada", "iex": "IEX"}
    # 1. per venue
    by = defaultdict(list)
    for r in eq:
        by[r["venue"]].append(r)
    rows = []
    for v in ("nasdaq", "iex", "chix", "bx", "psx"):
        rs = by.get(v, [])
        if not rs:
            continue
        rows.append({"venue": names[v], "stock_days": len(rs), "stocks": len({r["symbol"] for r in rs}), "days": len({r["date"] for r in rs}),
                     "first_day": min(r["date"] for r in rs), "last_day": max(r["date"] for r in rs),
                     "spread_bps": med(rs, "spread_bps_tw"), "one_tick_share": med(rs, "one_tick_frac"), "depth10_usd": med(rs, "depth10_notional_tw"),
                     "events_per_s": med(rs, "events_per_s"), "adds_per_trade": med(rs, "order_to_trade"), "hidden_share": med(rs, "hidden_share"),
                     "traded_usd": med(rs, "exec_notional"), "rv_1min_bps": med(rs, "rv_1min_bps")})
    write(out, "eq_venues", rows, "data/atlas/equities_*.csv (tools/data_atlas.py over the LOBSTER-format books of each venue)",
          "Medians over stock-days. Book statistics are time-weighted over 09:30-16:00 local time.")
    # 2. Nasdaq by year
    ny = defaultdict(list)
    for r in by.get("nasdaq", []):
        ny[r["date"][:4]].append(r)
    rows = [{"year": y, "stock_days": len(rs), "spread_bps": med(rs, "spread_bps_tw"), "one_tick_share": med(rs, "one_tick_frac"),
             "depth10_usd": med(rs, "depth10_notional_tw"), "events_per_s": med(rs, "events_per_s"), "adds_per_trade": med(rs, "order_to_trade"),
             "rv_1min_bps": med(rs, "rv_1min_bps")} for y, rs in sorted(ny.items())]
    write(out, "eq_nasdaq_year", rows, "data/atlas/equities_nasdaq.csv")
    # 3. ratio to Nasdaq on the same stock and day
    idx = {(r["venue"], r["symbol"], r["date"]): r for r in eq}
    rows = []
    for v in ("iex", "bx", "psx"):
        rr = defaultdict(list)
        for (vv, s, d), r in idx.items():
            n = idx.get(("nasdaq", s, d))
            if vv != v or n is None:
                continue
            for k in ("spread_bps_tw", "depth10_notional_tw", "exec_notional", "events_per_s"):
                a, b = fl(r.get(k)), fl(n.get(k))
                if a and b:
                    rr[k].append(a / b)
        if rr:
            rows.append({"venue": names[v], "pairs": len(rr["spread_bps_tw"]), "spread_ratio": round(st.median(rr["spread_bps_tw"]), 4),
                         "depth10_ratio": round(st.median(rr["depth10_notional_tw"]), 4), "traded_ratio": round(st.median(rr["exec_notional"]), 4),
                         "activity_ratio": round(st.median(rr["events_per_s"]), 4)})
    write(out, "eq_ratio", rows, "data/atlas/equities_*.csv", "Median over stock-days present on both venues of (venue value / Nasdaq value).")
    # 4. Nasdaq per stock, early vs late
    ps = defaultdict(lambda: defaultdict(list))
    for r in by.get("nasdaq", []):
        ps[r["symbol"]]["early" if r["date"] < "2022" else "late"].append(r)
    rows = []
    for s, d in sorted(ps.items()):
        e, l = d.get("early", []), d.get("late", [])
        rows.append({"stock": "META/FB" if s in ("META", "FB") else s, "days_2019_21": len(e), "days_2025_26": len(l),
                     "price_2019_21": med(e, "mid_open"), "price_2025_26": med(l, "mid_open"),
                     "spread_bps_2019_21": med(e, "spread_bps_tw"), "spread_bps_2025_26": med(l, "spread_bps_tw"),
                     "one_tick_2019_21": med(e, "one_tick_frac"), "one_tick_2025_26": med(l, "one_tick_frac"),
                     "depth10_usd_2019_21": med(e, "depth10_notional_tw"), "depth10_usd_2025_26": med(l, "depth10_notional_tw"),
                     "events_per_s_2025_26": med(l, "events_per_s"), "rv_1min_bps_2025_26": med(l, "rv_1min_bps")})
    merged = {}
    for r in rows:                       # FB (2019-21) and META (2025-26) are one company
        k = r["stock"]
        if k in merged:
            for c, v in r.items():
                if merged[k].get(c) in (None, 0) and v not in (None, 0):
                    merged[k][c] = v
        else:
            merged[k] = r
    write(out, "eq_stock", list(merged.values()), "data/atlas/equities_nasdaq.csv", "FB (2019-21) and META (2025-26) are shown as one company.")
    # 5. crypto
    C = load("crypto.csv")
    if C:
        src = {"bybit": "Bybit perpetual", "bybit_spot": "Bybit spot", "okx": "OKX spot", "coinbase": "Coinbase spot", "binance": "Binance futures"}
        bs = defaultdict(list)
        for r in C:
            bs[(r["source"], r["pair"])].append(r)
        rows = []
        for (s, p), rs in sorted(bs.items()):
            rows.append({"key": f"{s}|{p}", "venue": src[s], "pair": p, "days": len(rs), "first_day": min(r["date"] for r in rs), "last_day": max(r["date"] for r in rs),
                         "spread_bps": med(rs, "spread_bps_med"), "top1_usd": med(rs, "top1_usd"), "depth_10bps_usd": med(rs, "depth_10bps_usd"),
                         "depth_1pct_usd": med(rs, "depth_1pct_usd"), "book_reach_bps": med(rs, "book_reach_bps_med"), "updates_per_s": med(rs, "updates_per_s"),
                         "volume_usd": med(rs, "volume_usd"), "mean_trade_usd": med(rs, "mean_trade_usd"), "rv_1min_bps": med(rs, "rv_1min_bps")})
        write(out, "cr_source", rows, "data/atlas/crypto.csv (tools/crypto_atlas.py: 1st and 15th of each month since 2023, UTC days)",
              "A depth band is left empty when the stored book does not reach that far in at least half of the samples.")
        bq = defaultdict(list)
        for r in C:
            y, m = r["date"][:4], int(r["date"][5:7])
            bq[(r["source"], r["pair"], f"{y}-Q{(m - 1) // 3 + 1}")].append(r)
        rows = [{"key": f"{s}|{p}|{q}", "venue": src[s], "pair": p, "quarter": q, "days": len(rs), "spread_bps": med(rs, "spread_bps_med"),
                 "top1_usd": med(rs, "top1_usd"), "depth_1pct_usd": med(rs, "depth_1pct_usd"), "volume_usd": med(rs, "volume_usd"),
                 "rv_1min_bps": med(rs, "rv_1min_bps")} for (s, p, q), rs in sorted(bq.items())]
        write(out, "cr_quarter", rows, "data/atlas/crypto.csv")
    # 6. inventory
    inv = json.loads((A / "inventory.json").read_text())
    label = {"nasdaq_itch": "Nasdaq ITCH", "nasdaq_bx_itch": "Nasdaq BX ITCH", "nasdaq_psx_itch": "Nasdaq PSX ITCH", "chix_canada": "CHI-X Canada",
             "iex_deepplus_filtered": "IEX DEEP+ (filtered)", "bybit_perp_book": "Bybit perpetual books", "bybit_perp_trades": "Bybit perpetual trades",
             "bybit_spot_book": "Bybit spot books", "bybit_spot_trades": "Bybit spot trades", "okx_spot_book_400": "OKX spot books (400)",
             "okx_spot_trades": "OKX trades", "okx_spot_book_5000": "OKX spot books (5000)", "okx_swap_book_400": "OKX swap books (400)",
             "okx_swap_book_5000": "OKX swap books (5000)", "binance_futures_bookdepth": "Binance futures depth bands", "lobster_sample": "LOBSTER sample"}
    rows = []
    for k, lab in label.items():
        v = inv.get(k, {})
        if not v or v.get("missing"):
            rows.append({"key": k, "dataset": lab, "part": "", "files": 0, "days": 0, "first_day": None, "last_day": None, "GB": 0}); continue
        for g, s in v.items():
            rows.append({"key": f"{k}|{g}", "dataset": lab, "part": "" if g == "all" else g, "files": s["files_over_10kB"], "days": s["days"],
                         "first_day": s["first"], "last_day": s["last"], "GB": s["GB"]})
    for k, s in inv.get("tardis_coinbase", {}).items():
        if isinstance(s, dict):
            rows.append({"key": f"tardis|{k}", "dataset": "Tardis Coinbase " + ("books" if k.startswith("incremental") else "trades"), "part": k.split("/")[1],
                         "files": s["verified_files"], "days": s["verified_files"], "first_day": s["first"], "last_day": s["last"], "GB": s["GB"]})
    write(out, "inventory", rows, "data/atlas/inventory.json (tools/data_inventory.py, read from the files on disk)",
          "Files under 10 kB (server error pages) are not counted. Tardis counts only files that pass gzip -t.")
    conv = inv.get("converted_books", {})
    write(out, "converted", [{"venue": names[k], "stock_days": v["stock_days"], "stocks": v["symbols"], "days": v["days"]} for k, v in conv.items()],
          "data/atlas/inventory.json")
    # 7. integrity
    ok = defaultdict(lambda: defaultdict(int))
    for f in Path("/wd/users/s24124/BRACE/logs/data_integrity").glob("*.tsv"):
        last = {}
        for line in f.read_text().splitlines():
            stt, size, path = line.split("\t")
            last[path] = stt
        for stt in last.values():
            ok[f.stem][stt] += 1
    write(out, "integrity", [{"group": g, "ok": d.get("OK", 0), "bad": d.get("BAD", 0), "tiny": d.get("TINY", 0)} for g, d in sorted(ok.items())],
          "logs/data_integrity/*.tsv (tools/data_integrity.sh: unzip -t / gzip -t on every archive)")
    # 8. survey
    rows = list(csv.DictReader(open(A / "report" / "sources_survey.csv")))
    write(out, "survey", rows, "data/atlas/report/sources_survey.csv (written from the 2026-11-14 data survey)")
    # 9. limit-order advantage vs the test day's books (N25 Table 15b x atlas)
    t = list(csv.DictReader(open("/wd/users/s24124/BRACE_N25/report/tables/tab15b_fresh_per_stock_bps.csv")))
    num = lambda x: fl((x or "").replace("−", "-"))
    get = lambda m, s, c: next((num(r[c]) for r in t if r["Method"] == m and r["Set"] == s), None)
    day = {r["symbol"]: r for r in nas if r["date"] == "2025-12-12"}
    rows = []
    for s, sett in (("NVDA", "fresh stocks"), ("TSLA", "fresh stocks"), ("AMD", "fresh stocks"), ("AVGO", "fresh stocks"), ("NFLX", "fresh stocks"),
                    ("INTC", "original test day (training stocks)"), ("AAPL", "original test day (training stocks)"), ("GOOG", "original test day (training stocks)")):
        ac, lo = get("Almgren-Chriss", sett, s), get("TWAP with limit orders", sett, s)
        d = day.get(s, {})
        rows.append({"stock": s, "set": sett, "lo_minus_ac_bps": round(lo - ac, 2) if ac is not None and lo is not None else None,
                     "one_tick_share": fl(d.get("one_tick_frac")), "spread_bps": fl(d.get("spread_bps_tw")), "depth1_shares": fl(d.get("depth1_shares_tw"))})
    write(out, "lo_tick", rows, "BRACE_N25/report/tables/tab15b_fresh_per_stock_bps.csv and data/atlas/equities_nasdaq.csv (2025-12-12)",
          "Exploratory and not pre-registered: 8 stocks, one test day.")


if __name__ == "__main__":
    main()
