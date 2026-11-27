"""Amendment A9 report (configs/v2_prereg.yaml; exploratory, written after the core results): forty more held-out
stocks on simulators of their own periods, and the replay of the recorded order flow (brace.replay). Descriptive
only (A9c): per set the seed-mean of per-seed mean cost and CVaR95 (hs), ranks, the cheapest method; average rank
over the replay sets for the methods with all of them; the position of brace (brace - ac_cal, brace - stack, 95 %
seed-bootstrap intervals); every method's replay-minus-simulator difference on the matching sets.

Tables TA0-TA4 and figures FA1-FA2 in results/v2/{tables,figures}; report() returns the markdown for RESULTS.md.
Standalone: python -m brace.v2report.a9
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from brace.v2report import build as B
from brace.v2report import extension as X
from brace.v2report import stats as S

RP = [("Replay: test", ["rp_test"]), ("Replay: later test", ["rp_oot"]),
      ("Replay: held-out stocks", ["rp_heldout_test", "rp_heldout_oot"]),
      ("Replay: untouched stocks, test", ["rp_untouched_test"]), ("Replay: untouched stocks, later", ["rp_untouched_oot"]),
      ("Replay: forty stocks, test", ["rp_ho40_test"]), ("Replay: forty stocks, later", ["rp_ho40_oot"]),
      ("Replay: IEX, test", ["rp_iex_test"]), ("Replay: IEX, later", ["rp_iex_oot"]),
      ("Replay: CHI-X", ["rp_chix_test"]), ("Replay: LOBSTER 2012", ["rp_lob12"])]
SIM40 = [("Simulator: forty stocks, test", ["v2_ho40_test"]), ("Simulator: forty stocks, later", ["v2_ho40_oot"])]
# replay set(s) -> matching simulator set(s) (brace.exp.evaluation.REPLAY_MATCH; held-out pooled as in the primary sets)
PAIRS = [("Test", ["rp_test"], ["v2_test"]), ("Later test", ["rp_oot"], ["v2_oot"]),
         ("Held-out stocks", ["rp_heldout_test", "rp_heldout_oot"], ["v2_heldout_test", "v2_heldout_oot"]),
         ("Untouched, test", ["rp_untouched_test"], ["v2_untouched_test"]),
         ("Untouched, later", ["rp_untouched_oot"], ["v2_untouched_oot"]),
         ("Forty stocks, test", ["rp_ho40_test"], ["v2_ho40_test"]), ("Forty stocks, later", ["rp_ho40_oot"], ["v2_ho40_oot"]),
         ("IEX, test", ["rp_iex_test"], ["v2_iex_test"]), ("IEX, later", ["rp_iex_oot"], ["v2_iex_oot"]),
         ("CHI-X", ["rp_chix_test"], ["v2_chix_test"]), ("LOBSTER 2012", ["rp_lob12"], ["v2_lob12"])]
CHECKS = B.OUT / "a9"


def scores(blocks):
    """{measure: DataFrame blocks x methods}: seed-mean of per-seed mean cost / CVaR95 (hs), and seeds per cell."""
    out = {"mean": {}, "cvar": {}, "seeds": {}}
    for name, sets in blocks:
        df = B.sets_df(sets)
        if not len(df):
            continue
        for m in sorted(df.method.unique()):
            xm = B.seed_vals(df, m, "mean")
            out["mean"].setdefault(name, {})[m] = float(xm.mean())
            out["cvar"].setdefault(name, {})[m] = float(B.seed_vals(df, m, "cvar").mean())
            out["seeds"].setdefault(name, {})[m] = int(len(xm))
    order = [b[0] for b in blocks]
    return {k: pd.DataFrame(v).T.reindex([o for o in order if o in v]) for k, v in out.items()}


def checks_table():
    rows = []
    for f in sorted(CHECKS.glob("replay_checks_check_*.json")):
        d = json.loads(f.read_text())
        i, ii, iii, iv = (d["i_state_equals_record"], d["ii_twap_replay_vs_direct"], d["iii_simulator_rule_diagnostic"],
                          d["iv_graph_vs_eager"])
        rows.append({"Set": d["set"], "Episodes": d["episodes"], "Recorded events": d["events"],
                     "(i) events checked": i["events_checked"], "(i) mismatches": i["mismatches"],
                     "(ii) max |replay - direct| (hs)": f"{ii['max_abs_diff_hs']:.1e}",
                     "(iii) share reproduced": f"{iii['share_reproduced']:.3f}",
                     "(iv) graph - eager (hs)": ("n/a (CPU, no graphs)" if "not_applicable" in iv else
                                                 f"{max(iv['twap_max_abs_diff_hs'], iv['twap_l1_max_abs_diff_hs']):.1e}"),
                     "Pass": "yes" if d.get("pass") else "NO"})
    return B.save_table(pd.DataFrame(rows), "TA0_replay_checks",
                        "Checks of the replay simulator (A9b): (i) replayed book = recorded state after every event "
                        "(no order of the policy); (ii) market-order TWAP in the replay vs a direct computation from the "
                        "recorded states; (iii) diagnostic: share of recorded events the simulator's event rule "
                        "reproduces; (iv) CUDA-graph vs step-by-step replay.")


def all_table(sc, fname, caption):
    M = sc["mean"]
    if not len(M):
        return pd.DataFrame()
    R = M.rank(axis=1, method="average")
    complete = [m for m in M.columns if M[m].notna().all()]
    rows = []
    for m in M.columns:
        r = {"Method": X.lab(m), "Group": X.grp(m)}
        for name in M.index:
            r[name.replace("Replay: ", "").replace("Simulator: ", "")] = B.fmt(M.loc[name, m])
        r["Average rank"] = B.fmt(R[m].mean()) if m in complete else ""
        rows.append((R[m].mean() if m in complete else 1e9, r))
    t = pd.DataFrame([r for _, r in sorted(rows, key=lambda x: x[0])])
    return B.save_table(t, fname, caption)


def brace_table(sc, blocks, fname):
    rows = []
    for name, sets in blocks:
        if name not in sc["mean"].index:
            continue
        mrow, crow = sc["mean"].loc[name].dropna(), sc["cvar"].loc[name].dropna()
        if "brace" not in mrow:
            continue
        best = mrow.idxmin()
        r = {"Set": name, "Methods": len(mrow), "BRACE (hs)": B.fmt(mrow["brace"]),
             "BRACE rank, mean": f"{mrow.rank()['brace']:g}/{len(mrow)}",
             "BRACE rank, CVaR95": f"{crow.rank()['brace']:g}/{len(crow)}",
             "Cheapest method": f"{X.lab(best)} ({mrow[best]:.2f})"}
        df = B.sets_df(sets)
        xb = B.seed_vals(df, "brace", "mean")
        for ref, col in (("ac_cal", "BRACE - AC [95% CI]"), ("stack", "BRACE - PPO [95% CI]")):
            xr = B.seed_vals(df, ref, "mean")
            if len(xb) and len(xr):
                d, lo, hi = S.boot_diff(xb, xr)
                r[col] = f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                B.NUM.setdefault("a9", {}).setdefault("brace_position", {}).setdefault(name, {})[ref] = [d, lo, hi]
        rows.append(r)
    return B.save_table(pd.DataFrame(rows).fillna(""), fname,
                        "Position of BRACE (method brace) on the A9 sets: ranks among the methods evaluated there, the "
                        "cheapest method, and differences in mean cost (hs) with 95 % seed-bootstrap intervals "
                        "(descriptive, exploratory).")


def gap_rows():
    """Replay minus simulator, mean cost (hs), every method and matching pair: (label, method, d, lo, hi)."""
    out = []
    for label, rp, sim in PAIRS:
        a, b = B.sets_df(rp), B.sets_df(sim)
        if not len(a) or not len(b):
            continue
        for m in sorted(set(a.method.unique()) & set(b.method.unique())):
            xa, xb = B.seed_vals(a, m, "mean"), B.seed_vals(b, m, "mean")
            if len(xa) and len(xb):
                d, lo, hi = S.boot_diff(xa, xb)
                out.append((label, m, xa.mean(), xb.mean(), d, lo, hi))
    return out


def gap_tables(rows):
    if not rows:
        return pd.DataFrame()
    long = pd.DataFrame(rows, columns=["Pair", "method", "Replay (hs)", "Simulator (hs)", "d", "lo", "hi"])
    full = long.assign(Method=long.method.map(X.lab), Group=long.method.map(X.grp),
                       **{"Replay - simulator [95% CI]": [f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                                                          for d, lo, hi in zip(long.d, long.lo, long.hi)]})
    B.save_table(full[["Pair", "Method", "Group", "Replay (hs)", "Simulator (hs)", "Replay - simulator [95% CI]"]]
                 .round(2), "TA3_replay_minus_simulator_all",
                 "Replay minus simulator, mean cost (hs), every method on every matching pair of sets, with 95 % "
                 "seed-bootstrap intervals (A9c).")
    piv = long.pivot_table(index="method", columns="Pair", values="d")
    piv = piv[[p for p, _, _ in PAIRS if p in piv.columns]]
    t = pd.DataFrame({"Method": [X.lab(m) for m in piv.index], "Group": [X.grp(m) for m in piv.index]})
    for c in piv.columns:
        t[c] = [B.fmt(v) for v in piv[c].values]
    t["Mean over pairs"] = [B.fmt(v) for v in piv.mean(axis=1).values]
    t = t.iloc[np.argsort(piv.mean(axis=1).values)]
    B.NUM.setdefault("a9", {})["gap_mean_over_pairs"] = {m: float(v) for m, v in piv.mean(axis=1).items()}
    return B.save_table(t, "TA4_replay_minus_simulator",
                        "Replay minus simulator, mean cost (hs), per method and matching pair (negative = the method "
                        "is cheaper on the recorded order flow than on the simulator).")


def fig_replay_vs_sim(rows):
    if not rows:
        return
    plt = B._plt()
    long = pd.DataFrame(rows, columns=["Pair", "method", "rp", "sim", "d", "lo", "hi"])
    panels = [p for p in ("Test", "Held-out stocks", "Forty stocks, test", "IEX, test") if p in set(long.Pair)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), squeeze=False)
    for ax, p in zip(axes[0], panels):
        x = long[long.Pair == p]
        lo, hi = min(x.sim.min(), x.rp.min()), max(x.sim.max(), x.rp.max())
        ax.plot([lo, hi], [lo, hi], color="#8f8e88", lw=1)
        for _, r in x.iterrows():
            g = X.grp(r.method)
            ax.plot(r.sim, r.rp, X.GMARK[g], color=X.GCOL[g], ms=5 if r.method not in X.HIGHLIGHT else 9, mec="white",
                    mew=0.6, alpha=0.9)
            if r.method in X.HIGHLIGHT:
                ax.annotate(X.HIGHLIGHT[r.method], (r.sim, r.rp), xytext=(5, 3), textcoords="offset points", fontsize=7)
        ax.set_title(p, fontsize=9)
        ax.set_xlabel("Simulator, mean cost (hs)")
    axes[0][0].set_ylabel("Replay, mean cost (hs)")
    hs = [plt.Line2D([], [], ls="", marker=X.GMARK[g], color=X.GCOL[g], ms=6, label=g) for g in X.GROUPS]
    fig.legend(handles=hs, loc="upper center", ncol=len(X.GROUPS), bbox_to_anchor=(0.5, 0.0), fontsize=7)
    B._save(fig, "FA1_replay_vs_simulator")
    plt.close(fig)


def report(cfg=None):
    md = ["", "# Amendment A9: forty more held-out stocks and replay of the recorded order flow (exploratory)", "",
          "Written after the core results (configs/v2_prereg.yaml A9); descriptive, every method treated the same.", ""]
    ck = checks_table()
    md += ["## Replay checks", "", ck.to_markdown(index=False) if len(ck) else "(not run yet)", ""]
    sc = scores(RP + SIM40)
    t = all_table(sc, "TA1_all_methods_A9", "Mean cost (hs) of every method on the A9 sets; average rank over the sets "
                  "for the methods with results on all of them.")
    md += ["## Every method on the A9 sets", "", t.to_markdown(index=False) if len(t) else "(no results yet)", ""]
    bt = brace_table(sc, RP + SIM40, "TA2_BRACE_position_A9")
    md += ["## Position of BRACE", "", bt.to_markdown(index=False) if len(bt) else "(no results yet)", ""]
    rows = gap_rows()
    gt = gap_tables(rows)
    md += ["## Replay minus simulator", "", gt.to_markdown(index=False) if len(gt) else "(no matching pairs yet)", ""]
    fig_replay_vs_sim(rows)
    return md


if __name__ == "__main__":
    lines = report()
    (B.OUT / "A9.md").write_text("\n".join(lines) + "\n")
    (B.OUT / "numbers_a9.json").write_text(json.dumps(B.NUM.get("a9", {}), indent=1))
    print("V2_A9_REPORT_DONE", len(lines), "lines")
