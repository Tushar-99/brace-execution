"""Stock selection of prereg amendment A9a (configs/v2_prereg.yaml), from the per-symbol ITCH activity tables written by
scripts/a9_symstats.sh (markets/ho40/data/symstats/<date>.tsv):

  stock directory of 2025-11-28: market category Q, issue classification C, not an ETP, authenticity P; last visible
  trade price (C or P message) >= 5 USD; ranked by visible executions (E + C) on 2025-11-28, ties by symbol; the 40
  highest-ranked symbols not among the 20 study stocks (META counts as FB) with >= 1 visible execution under the same
  symbol on each of the 8 test and later-test days.

Writes markets/ho40/selection.csv (every eligible symbol, its rank, the day checks, selected yes / no) and prints the
YAML line for configs/base.yaml (v2_markets.ho40).   python -I scripts/a9_select_ho40.py
"""
import sys
from pathlib import Path

import pandas as pd

F = Path(__file__).resolve().parents[1]
S = F / "markets" / "ho40" / "data" / "symstats"
SEL_DAY = "2025-11-28"
EVAL_DAYS = ["2025-12-08", "2025-12-09", "2025-12-10", "2025-12-11", "2025-12-12", "2026-05-15", "2026-05-18", "2026-06-12"]
STUDY = {"AAPL", "AMD", "AMZN", "AVGO", "CMCSA", "CSCO", "FB", "META", "GOOG", "INTC", "MSFT", "NFLX", "NVDA", "PEP",
         "PYPL", "QCOM", "TSLA", "ADBE", "COST", "MU", "SBUX",
         "GOOGL"}   # other share class of a study company (A9a clarification)
N = 40


def read(d):
    return pd.read_csv(S / f"{d}.tsv", sep="\t", dtype={"symbol": str, "market_category": str, "issue_class": str,
                                                          "etp_flag": str, "authenticity": str}, keep_default_na=False)


def main():
    missing = [d for d in [SEL_DAY] + EVAL_DAYS if not (S / f"{d}.tsv").exists()]
    if missing:
        sys.exit(f"symstats missing for {missing}")
    sel = read(SEL_DAY)
    el = sel[(sel.market_category == "Q") & (sel.issue_class == "C") & (sel.etp_flag != "Y")
             & (sel.authenticity == "P") & (sel.last_px >= 5.0) & ~sel.symbol.isin(STUDY)].copy()
    el = el.sort_values(["n_exec", "symbol"], ascending=[False, True]).reset_index(drop=True)
    el["rank"] = el.index + 1
    for d in EVAL_DAYS:
        x = read(d).groupby("symbol").n_exec.sum()
        el[f"exec_{d}"] = el.symbol.map(x).fillna(0).astype(int)
    el["all_days"] = (el[[f"exec_{d}" for d in EVAL_DAYS]] >= 1).all(axis=1)
    picked = el[el.all_days].head(N).symbol.tolist()
    el["selected"] = el.symbol.isin(picked)
    out = F / "markets" / "ho40" / "selection.csv"
    cols = ["rank", "symbol", "n_exec", "exec_shares", "n_add", "last_px", "market_category", "issue_class",
            "etp_flag", "authenticity", "all_days", "selected"] + [f"exec_{d}" for d in EVAL_DAYS]
    el[cols].to_csv(out, index=False)
    skipped = el[(~el.all_days) & (el["rank"] <= el.loc[el.selected, "rank"].max())].symbol.tolist()
    print(f"eligible {len(el)}; selected {len(picked)} (ranks 1-{el.loc[el.selected, 'rank'].max()}); "
          f"skipped for a missing day: {skipped}")
    print("  ho40: [" + ", ".join(sorted(picked)) + "]")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
