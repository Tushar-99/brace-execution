"""A14 amendment 2: scenarios where Almgren-Chriss may fail (PLAN_A14_amend2.md).

  python scenarios.py discover        -> out/F7_discovery.json   (11 old replay sets, exploratory, BH)
  python scenarios.py confirm         -> out/F7_confirmation.json (fresh days, carried-forward pairs, Holm)

Episode labels come from the recorded market path of each episode window (policy-independent in the replay).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402
from analyze import FOCUS, GRID, seed_runs  # noqa: E402

BURN = 20.0
FEATS = ["vol", "trend", "depth", "imb", "act", "size"]
rng = np.random.default_rng(20261128)
FR = S.A13 / "roots" / "fresh"


def episode_features(npz_path, T):
    """T: per-episode horizon in seconds (from any episode file of the set). Returns dict of feature arrays."""
    z = np.load(npz_path)
    t, p, q, st, en, q0 = z["t"], z["p"], z["q"], z["start"], z["end"], z["q0"]
    B = len(st)
    out = {k: np.zeros(B) for k in ("vol", "trend", "depth", "imb", "act")}
    for b in range(B):
        tt, pp, qq = t[st[b]:en[b]], p[st[b]:en[b]], q[st[b]:en[b]]
        i0 = np.searchsorted(tt, BURN, side="right")           # events at or before the episode start
        i1 = np.searchsorted(tt, BURN + T[b], side="right")
        p_start = pp[i0 - 1] if i0 > 0 else 0.0
        seg = np.concatenate([[p_start], pp[i0:i1]])
        dp = np.diff(seg)
        out["vol"][b] = float((dp.astype(np.float64) ** 2).sum()) / (T[b] / 60.0)
        out["trend"][b] = float(seg[-1] - seg[0])
        qs = qq[i0 - 1] if i0 > 0 else q0[b]
        bid, ask = np.clip(qs[:3], 0, None), np.clip(qs[3:6], 0, None)
        out["depth"][b] = float(bid.sum())
        out["imb"][b] = float((bid[0] - ask[0]) / (bid[0] + ask[0])) if bid[0] + ask[0] > 0 else 0.0
        out["act"][b] = (i1 - i0) / (T[b] / 60.0)
    return out


def tercile(x):
    r = rankdata(x, method="average") / len(x)
    return np.digitize(r, [1 / 3, 2 / 3], right=True)


def groups_for(feat_by_comp, ep_by_comp, comps):
    """Within-set terciles (the set = its components pooled). Returns {group: bool mask over pooled episodes}."""
    F = {k: np.concatenate([feat_by_comp[c][k] for c in comps]) for k in FEATS[:-1]}
    F["size"] = np.concatenate([ep_by_comp[c]["q_frac"].to_numpy(np.float64) for c in comps])
    T = np.concatenate([ep_by_comp[c]["T"].to_numpy(np.float64) for c in comps])
    G = {}
    for k in FEATS:
        b = tercile(F[k])
        for i, lab in enumerate(("low", "mid", "high")):
            G[f"{k}:{lab}"] = b == i
    G["T:short"], G["T:long"] = T <= np.median(np.unique(T)), T > np.median(np.unique(T))
    return G


def gstats(x, w, G):
    return {g: S.wstats(x[m], w[:, m]) for g, m in G.items()}


def frontier_D_all(pm, pc, sched):
    """pm, pc: [R+1]; sched {name: (mean[R+1], cvar[R+1])}. Returns D[R+1], reach[R+1]."""
    M = np.stack([v[0] for v in sched.values()])
    C = np.stack([v[1] for v in sched.values()])
    D, rc = np.empty(len(pm)), np.empty(len(pm), bool)
    for r in range(len(pm)):
        D[r], rc[r] = S.frontier_D(pm[r], pc[r], M[:, r], C[:, r])
    return D, rc


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# ----------------------------------------------------------------------------------------------- discovery
def discover():
    R = 2000
    RB = S.ReplayBoot(R=R, col="is_hs")
    methods = sorted({p.stem.rsplit("_s", 1)[0] for p in (S.STUDY_EP / "rp_test").glob("*@*_s*.parquet")})
    feat, eps = {}, {}
    for name, comps in S.SETS:
        for c in comps:
            eps[c] = pd.read_parquet(S.STUDY_EP / c / "twap@qrr_s0.parquet", columns=["T", "q_frac", "asset"])
            feat[c] = episode_features(S.WIN / f"{c}_2048.npz", eps[c]["T"].to_numpy(np.float64))
        print("features", name, flush=True)
    setG = {name: groups_for(feat, eps, comps) for name, comps in S.SETS}
    gnames = list(setG[S.SETS[0][0]])
    sizes = {g: int(sum(setG[n][g].sum() for n, _ in S.SETS)) for g in gnames}

    def avg_over_sets(files_by_comp, boot=True):
        per = {}
        for name, comps in S.SETS:
            x = np.concatenate([pd.read_parquet(files_by_comp(c), columns=["is_hs"]).is_hs.to_numpy(np.float64) for c in comps])
            w = RB.ep_w(comps) if boot else np.ones((1, len(x)))
            per[name] = gstats(x, w, setG[name])
        return {g: (np.mean([per[n][g][0] for n, _ in S.SETS], 0), np.mean([per[n][g][1] for n, _ in S.SETS], 0))
                for g in gnames}

    ac = {f"ac:{k}": avg_over_sets(lambda c, k=k: S.OUT / "E1" / c / f"ac:{k}.parquet") for k in GRID}
    res = {"group_sizes_11sets": sizes, "focus": {}, "ranks": {}}
    tests = []
    for m in FOCUS:
        runs = seed_runs(m)
        per = {r: avg_over_sets(lambda c, r=r: S.STUDY_EP / c / f"{r}.parquet") for r in runs}
        res["focus"][m] = {}
        for g in gnames:
            pm = S.seed_combine({r: per[r][g][0] for r in runs}, {"m": runs}, R, rng)["m"]
            pc = S.seed_combine({r: per[r][g][1] for r in runs}, {"m": runs}, R, rng)["m"]
            D, rc = frontier_D_all(pm, pc, {n: ac[n][g] for n in ac})
            c = np.where(rc, D, -np.abs(D) - 1e-9)
            p = float((c[1:] >= 0).mean())
            res["focus"][m][g] = {"mean": round(float(pm[0]), 4), "cvar": round(float(pc[0]), 4), "D": round(float(D[0]), 4),
                                  "reachable": bool(rc[0]), "ci95": S.interval(D[1:]), "p_D_below0": p}
            tests.append((m, g, p))
        print("focus", m, {g: res["focus"][m][g]["D"] for g in gnames}, flush=True)
    q = bh([t[2] for t in tests])
    for (m, g, _), qq in zip(tests, q):
        res["focus"][m][g]["q_BH"] = round(float(qq), 4)
    res["carried_forward"] = [[m, g] for (m, g, _), qq in zip(tests, q) if qq < 0.10]
    # point estimates of every stored method per group, and ranks (1 = best) of the focus methods
    allm = {}
    for mm in methods:
        runs = seed_runs(mm)
        per = [avg_over_sets(lambda c, r=r: S.STUDY_EP / c / f"{r}.parquet", boot=False) for r in runs]
        allm[mm] = {g: (float(np.mean([p[g][0][0] for p in per])), float(np.mean([p[g][1][0] for p in per]))) for g in gnames}
    for g in gnames:
        sm = np.array([ac[n][g][0][0] for n in ac])
        sc = np.array([ac[n][g][1][0] for n in ac])
        tab = {mm: {"mean": v[g][0], "cvar": v[g][1], "D": S.frontier_D(v[g][0], v[g][1], sm, sc)[0]} for mm, v in allm.items()}
        rk = {}
        for key in ("mean", "cvar", "D"):
            order = sorted(tab, key=lambda mm: tab[mm][key])
            rk[key] = {mm: order.index(mm) + 1 for mm in FOCUS}
            rk[key + "_best3"] = order[:3]
        learned = [mm for mm in tab if mm.split("@")[0] not in S.STANDARD]
        rk["learned_below_frontier_point"] = sorted(mm for mm in learned if tab[mm]["D"] < 0)
        res["ranks"][g] = rk
    res["all_methods_point"] = {mm: {g: [round(allm[mm][g][0], 4), round(allm[mm][g][1], 4)] for g in gnames} for mm in allm}
    (S.OUT / "F7_discovery.json").write_text(json.dumps(res, indent=1))
    print("carried forward:", res["carried_forward"], flush=True)


# ----------------------------------------------------------------------------------------------- confirmation
def confirm():
    R = 10000
    disc = json.load(open(S.OUT / "F7_discovery.json"))
    pairs = disc["carried_forward"]
    days = json.load(open(FR / "fresh_days.json"))["days"]
    W = np.vstack([np.ones(len(days)), np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
                                                  for _ in range(R)])])
    npz = FR / "results" / "replay_windows" / "rp_fresh_4096.npz"
    epd = np.load(npz)["meta"][:, 0].astype(int)
    w = W[:, epd]
    ep = pd.read_parquet(S.OUT / "E5" / "rp_fresh" / "run:twap@qrr_s0.parquet", columns=["T", "q_frac", "asset"])
    feat = {"rp_fresh": episode_features(npz, ep["T"].to_numpy(np.float64))}
    G = groups_for(feat, {"rp_fresh": ep}, ["rp_fresh"])
    res = {"pairs": pairs, "registered_rule": {}, "deep_book_h0": {}}
    for label, src, acs in (("registered_rule", S.OUT / "E5" / "rp_fresh", GRID),
                            ("deep_book_h0", S.OUT / "F1" / "rp_fresh" / "h0", [0.01, 1, 2, 4, 8, 32])):
        if not all((src / f"ac:{k}.parquet").exists() for k in acs):
            res[label] = "incomplete"
            continue
        ld = lambda n: pd.read_parquet(src / f"{n}.parquet", columns=["is_hs"]).is_hs.to_numpy(np.float64)  # noqa: E731
        ac = {f"ac:{k}": gstats(ld(f"ac:{k}"), w, G) for k in acs}
        ps = []
        for m, g in pairs:
            runs = [r for r in seed_runs(m) if (src / f"run:{r}.parquet").exists()]
            per = {r: gstats(ld(f"run:{r}"), w, {g: G[g]})[g] for r in runs}
            pm = S.seed_combine({r: per[r][0] for r in runs}, {"m": runs}, R, rng)["m"]
            pc = S.seed_combine({r: per[r][1] for r in runs}, {"m": runs}, R, rng)["m"]
            D, rc = frontier_D_all(pm, pc, {n: ac[n][g] for n in ac})
            c = np.where(rc, D, -np.abs(D) - 1e-9)
            p = float((c[1:] >= 0).mean())
            ps.append(p)
            res[label][f"{m}|{g}"] = {"n_episodes": int(G[g].sum()), "mean": round(float(pm[0]), 4), "cvar": round(float(pc[0]), 4),
                                      "D": round(float(D[0]), 4), "reachable": bool(rc[0]), "ci95": S.interval(D[1:]), "p_D_below0": p}
        if ps:                                               # Holm across the carried-forward pairs
            o = np.argsort(ps)
            adj, run = np.empty(len(ps)), 0.0
            for i, j in enumerate(o):
                run = max(run, min(1.0, (len(ps) - i) * ps[j]))
                adj[j] = run
            for (m, g), a in zip(pairs, adj):
                res[label][f"{m}|{g}"]["p_holm"] = round(float(a), 4)
                res[label][f"{m}|{g}"]["confirmed"] = bool(a < 0.05) if label == "registered_rule" else None
        print(label, json.dumps(res[label]), flush=True)
    (S.OUT / "F7_confirmation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"discover": discover, "confirm": confirm}[sys.argv[1]]()
