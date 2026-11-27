"""Descriptive companion to brace.v2report.a9 (A9c, exploratory): average rank over the eleven replay sets for mean cost
and for CVaR95, the simulator sets' average rank of the same methods (A6 extension, primary + markets: the sets
paired with the replay sets in a9.PAIRS), and the Spearman correlation between simulator and replay mean cost per
matching pair. Writes results/v2/tables/TA5_replay_rank_summary.csv and results/v2/numbers_a9_ranks.json.
    PYTHONPATH=src python scripts/a9_cvar_summary.py
"""
import json

import pandas as pd
from scipy.stats import spearmanr

from brace.v2report import a9 as A
from brace.v2report import build as B
from brace.v2report import extension as X

sc = A.scores(A.RP)
sim_blocks = [(label, sim) for label, _, sim in A.PAIRS]
ss = A.scores(sim_blocks)
out = {}
rows = []
Rm, Rc = sc["mean"].rank(axis=1), sc["cvar"].rank(axis=1)
Sm, Sc = ss["mean"].rank(axis=1), ss["cvar"].rank(axis=1)
for m in sc["mean"].columns:
    rows.append({"Method": X.lab(m), "Group": X.grp(m), "method": m,
                 "Replay: avg rank, mean": Rm[m].mean(), "Replay: avg rank, CVaR95": Rc[m].mean(),
                 "Replay: avg mean cost (hs)": sc["mean"][m].mean(), "Replay: avg CVaR95 (hs)": sc["cvar"][m].mean(),
                 "Simulator: avg rank, mean": Sm[m].mean() if m in Sm else float("nan"),
                 "Simulator: avg rank, CVaR95": Sc[m].mean() if m in Sc else float("nan")})
t = pd.DataFrame(rows).sort_values("Replay: avg rank, mean")
B.save_table(t.drop(columns="method").round(2), "TA5_replay_rank_summary",
             "Average rank over the eleven replay sets (mean cost and CVaR95) and over the matching simulator sets, "
             "per method (descriptive, exploratory; ties share the average rank).")
rho = {}
# Spearman per pair: simulator mean vs replay mean of the same methods (A.PAIRS and A.RP list the sets in one order)
for (label, rp_sets, sim_sets), (rname, rsets) in zip(A.PAIRS, A.RP):
    assert rsets == rp_sets, (label, rname)
    if rname not in sc["mean"].index or label not in ss["mean"].index:
        continue
    rho[label] = {}
    for meas in ("mean", "cvar"):
        x, y = ss[meas].loc[label], sc[meas].loc[rname]
        common = x.dropna().index.intersection(y.dropna().index)
        r, p = spearmanr(x[common], y[common])
        rho[label][meas] = round(float(r), 3)
    rho[label]["methods"] = int(len(common))
out["spearman_sim_vs_replay"] = rho
out["top10_replay_mean"] = t.head(10)[["method", "Replay: avg rank, mean"]].values.tolist()
out["top10_replay_cvar"] = t.sort_values("Replay: avg rank, CVaR95").head(10)[["method", "Replay: avg rank, CVaR95"]].values.tolist()
(B.OUT / "numbers_a9_ranks.json").write_text(json.dumps(out, indent=1))
pd.set_option("display.width", 250)
print(t.drop(columns="method").round(2).to_string(index=False))
print(json.dumps(rho, indent=1))
