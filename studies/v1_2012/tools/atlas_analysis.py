"""Summaries for the data atlas report, computed from the atlas tables (so every number in the report can be rebuilt):
  python -I tools/atlas_analysis.py OUT.json data/atlas/equities_nasdaq.csv data/atlas/equities_venues.csv \
         [data/atlas/equities_iex.csv] --crypto data/atlas/crypto.csv
Sections: per-venue medians (equities), Nasdaq by year, same symbol-day ratios of each venue to Nasdaq, per-stock
Nasdaq profile (2019-21 vs 2025-26), crypto medians per source and pair, crypto by quarter, same-day crypto ratios to
the Bybit perpetual, and daily-volatility ranges (regime coverage) per dataset.
Medians ignore missing values; ratios use only symbol-days present in both venues.
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict


def fl(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def med(rows, k):
    xs = [v for v in (fl(r.get(k)) for r in rows) if v is not None]
    return st.median(xs) if xs else None


def q(rows, k, p):
    xs = sorted(v for v in (fl(r.get(k)) for r in rows) if v is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def load(p):
    return [r for r in csv.DictReader(open(p)) if not r.get("error")]


EQ = ["spread_bps_tw", "spread_ticks_tw", "one_tick_frac", "depth1_shares_tw", "depth5_notional_tw", "depth10_notional_tw",
      "events_per_s", "order_to_trade", "cancel_to_add", "hidden_share", "exec_notional", "n_exec_visible", "mean_trade_shares",
      "rv_1min_bps", "locked_frac", "crossed_frac"]
CR = ["spread_bps_med", "top1_usd", "depth_10bps_usd", "depth_50bps_usd", "depth_1pct_usd", "depth_5pct_usd", "book_reach_bps_med",
      "updates_per_s", "trades", "volume_usd", "mean_trade_usd", "rv_1min_bps", "max_gap_s", "gaps_over_5s", "crossed_frac"]


def main():
    args = sys.argv[1:]
    crypto = None
    if "--crypto" in args:
        i = args.index("--crypto"); crypto = args[i + 1]; del args[i:i + 2]
    out, files = args[0], args[1:]
    rows = [r for p in files for r in load(p)]
    rows = [r for r in rows if not (r["symbol"] == "FB" and r["date"] > "2022")]     # FB after the rename: other security
    res = {"equities": {}, "crypto": {}}
    by = defaultdict(list)
    for r in rows:
        by[r["venue"]].append(r)
    res["equities"]["per_venue"] = {v: {"stock_days": len(rs), "symbols": len({r["symbol"] for r in rs}), "days": len({r["date"] for r in rs}),
                                        **{k: med(rs, k) for k in EQ}, "rv_p10": q(rs, "rv_1min_bps", .1), "rv_p90": q(rs, "rv_1min_bps", .9)}
                                    for v, rs in by.items()}
    ny = defaultdict(list)
    for r in by.get("nasdaq", []):
        ny[r["date"][:4]].append(r)
    res["equities"]["nasdaq_by_year"] = {y: {"stock_days": len(rs), **{k: med(rs, k) for k in EQ}} for y, rs in sorted(ny.items())}
    idx = {(r["venue"], r["symbol"], r["date"]): r for r in rows}
    ratios = {}
    for v in by:
        if v == "nasdaq":
            continue
        rr = defaultdict(list)
        for (vv, s, d), r in idx.items():
            n = idx.get(("nasdaq", s, d))
            if vv != v or n is None:
                continue
            for k in ("spread_bps_tw", "depth1_shares_tw", "depth10_notional_tw", "exec_notional", "events_per_s", "rv_1min_bps"):
                a, b = fl(r.get(k)), fl(n.get(k))
                if a and b:
                    rr[k].append(a / b)
        if rr:
            ratios[v] = {k: {"median_ratio": st.median(x), "n": len(x)} for k, x in rr.items()}
    res["equities"]["ratio_to_nasdaq_same_symbol_day"] = ratios
    ps = defaultdict(lambda: {"2019-21": [], "2025-26": []})
    for r in by.get("nasdaq", []):
        ps[r["symbol"]]["2019-21" if r["date"] < "2022" else "2025-26"].append(r)
    res["equities"]["nasdaq_per_stock"] = {s: {p: {"days": len(rs), **{k: med(rs, k) for k in ("spread_bps_tw", "one_tick_frac", "depth10_notional_tw", "events_per_s", "rv_1min_bps", "mid_open")}}
                                               for p, rs in d.items() if rs} for s, d in sorted(ps.items())}
    if crypto:
        C = load(crypto)
        bs = defaultdict(list)
        for r in C:
            bs[(r["source"], r["pair"])].append(r)
        res["crypto"]["per_source_pair"] = {f"{s}|{p}": {"days": len(rs), "first": min(r["date"] for r in rs), "last": max(r["date"] for r in rs),
                                                         **{k: med(rs, k) for k in CR}} for (s, p), rs in sorted(bs.items())}
        bq = defaultdict(list)
        for r in C:
            y, m = r["date"][:4], int(r["date"][5:7])
            bq[(r["source"], r["pair"], f"{y}Q{(m - 1) // 3 + 1}")].append(r)
        res["crypto"]["by_quarter"] = {f"{s}|{p}|{qq}": {"days": len(rs), **{k: med(rs, k) for k in ("spread_bps_med", "top1_usd", "depth_10bps_usd", "depth_1pct_usd", "volume_usd", "rv_1min_bps")}}
                                       for (s, p, qq), rs in sorted(bq.items())}
        ci = {(r["source"], r["pair"], r["date"]): r for r in C}
        cr = {}
        for (s, p, d), r in ci.items():
            b = ci.get(("bybit", p, d))
            if s == "bybit" or b is None:
                continue
            for k in ("spread_bps_med", "top1_usd", "depth_10bps_usd", "depth_1pct_usd", "volume_usd", "rv_1min_bps"):
                a, c = fl(r.get(k)), fl(b.get(k))
                if a and c:
                    cr.setdefault(f"{s}|{p}", {}).setdefault(k, []).append(a / c)
        res["crypto"]["ratio_to_bybit_perp_same_day"] = {sp: {k: {"median_ratio": st.median(x), "n": len(x)} for k, x in d.items()} for sp, d in sorted(cr.items())}
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
