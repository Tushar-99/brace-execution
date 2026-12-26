"""Nasdaq 2025 study: independent check of results/n25/summary.json.

Recomputes every reported number from the raw episode files without importing any project code (own statistics:
CVaR, bootstrap, Welch t-test, Holm) and compares with the summary.   python scripts/n25_verify.py [study root]
Writes <root>/report/verification_report.md; exit code 1 on any mismatch.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/wd/users/s24124/BRACE_N25")
EP, OUT = ROOT / "results" / "episodes", ROOT / "results" / "n25"
NB, ALPHA, MARGIN, TOL = 5000, 0.95, 0.10, 1e-6
S10, S5 = list(range(10)), list(range(5))
G = {"hybrid": ("ppo_es@qr", S10), "ppo": ("stack@qr", S10), "es": ("es@qr", S10), "ppo_matched": ("stack@qr_it200", S5),
     "ppo_qrr": ("stack@qrr", S5), "brace": ("brace@qrr", S5), "ensemble": ("a4@qrr", S5), "lnac": ("lnac@qrr", S5),
     "twap": ("twap@qrr", [0]), "twap_l1": ("twap_l1@qrr", [0]), "vwap": ("vwap@qrr", [0]), "ac_cal": ("ac_cal@qrr", [0]),
     "best_expert": ("best_expert@qrr", [0])}
PRIMARY = {"test_day": ["e4"], "out_of_time": ["n25_oot"], "held_out_stocks": ["n25_heldout_test", "n25_heldout_oot"]}
FAM = {"primary": ("hybrid", "ppo"), "vs_es": ("hybrid", "es"), "vs_ppo_matched": ("hybrid", "ppo_matched"), "es_vs_ppo": ("es", "ppo")}


def cvar(x):
    x = np.sort(np.asarray(x, float))
    return float(x[int(math.floor(ALPHA * len(x))):].mean())


def seedvals(sets, g, f):
    base, seeds = G[g]
    out = []
    for s in seeds:
        v = []
        for st in sets:
            p = EP / st / f"{base}_s{s}.parquet"
            if p.exists():
                v.append(f(pd.read_parquet(p, columns=["is_hs"]).is_hs.values.astype(np.float64)))
        if len(v) == len(sets):
            out.append(float(np.mean(v)))
        elif v:
            out.append(float(np.mean(v)))
    return np.array(out)


def bdiff(a, b):
    rng = np.random.default_rng(0)
    da = a[rng.integers(0, len(a), (NB, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(da - db, 2.5)), float(np.percentile(da - db, 97.5))


def holm(p):
    p = np.asarray(p, float)
    out, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def main():
    S = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}   # absent: part 2 only
    fails, n = [], 0

    def chk(name, a, b):
        nonlocal n
        n += 1
        if not (abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b))) or (math.isnan(float(a)) and math.isnan(float(b)))):
            fails.append(f"{name}: recomputed {a} vs reported {b}")

    for label, (ra, rb) in FAM.items():
        if label not in S:
            continue
        rows, ps = [], []
        for name, sets in PRIMARY.items():
            for col, f in (("mean cost", np.mean), ("CVaR", cvar)):
                a, b = seedvals(sets, ra, f), seedvals(sets, rb, f)
                if len(a) < 2 or len(b) < 2:
                    continue
                d, lo, hi = bdiff(a, b)
                p = float(ss.ttest_ind(a, b, equal_var=False).pvalue)
                rows.append((name, col, a, b, d, lo, hi, p))
                ps.append(p)
        ph = holm(ps) if ps else []
        rep = {(r["setting"], r["measure"]): r for r in S[label]["rows"]}
        nb = nn = 0
        for (name, col, a, b, d, lo, hi, p), q in zip(rows, ph):
            r = rep[(name, col)]
            k = f"{label}|{name}|{col}"
            for x, y, t in ((a.mean(), r["ref_mean"], "ref"), (b.mean(), r["other_mean"], "other"), (d, r["diff"], "diff"),
                            (lo, r["ci_lo"], "lo"), (hi, r["ci_hi"], "hi"), (p, r["welch_p"], "p"), (q, r["p_holm"], "holm")):
                chk(f"{k}|{t}", x, y)
            better = d < 0 and hi < 0 and q < 0.05
            nb += better
            nn += hi < MARGIN
            if bool(r["better"]) != bool(better):
                fails.append(f"{k}: verdict 'better' differs")
        chk(f"{label}|n_better", nb, S[label]["n_better"])
        chk(f"{label}|n_not_worse", nn, S[label]["n_not_worse"])
        if label == "primary":
            sup = len(rows) == 6 and nb >= 3 and nn == 6
            if bool(S.get("headline_supported")) != bool(sup):
                fails.append("headline verdict differs")
    for r in S.get("groups", []):
        sets = PRIMARY.get(r["setting"], [r["setting"]])
        for col, f in (("mean_hs", np.mean), ("cvar_hs", cvar)):
            x = seedvals(sets, r["group"], f)
            if len(x):
                chk(f"group|{r['setting']}|{r['group']}|{col}", x.mean(), r[col])
    for g, v in S.get("risk_budget", {}).items():
        base, _ = G[g]
        fr = []
        for s in S5:
            p = EP / "e8" / f"{base}_s{s}.parquet"
            if not p.exists():
                continue
            d = pd.read_parquet(p, columns=["is_hs", "kappa"])
            ok = []
            for k, x in d.groupby(d.kappa.round(4)):
                rng = np.random.default_rng(0)
                x = x.is_hs.values.astype(np.float64)
                ub = np.percentile([cvar(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)], 95)
                ok.append(ub <= k)
            fr.append(float(np.mean(ok)))
        chk(f"risk_budget|{g}", np.mean(fr), v["fraction_mean"])
    # ---- part 2: method search
    sp = OUT.parent / "n25_search" / "summary.json"
    if sp.exists():
        R = json.load(open(sp))
        CAND = {"PPO": ("stack@qr", S10), "A2C": ("a2c@qr", S5), "Double DQN": ("ddqn_place@qr", S5),
                "Logistic-normal actor-critic": ("lnac@qr", S5), "OpenAI-ES": ("es@qr", S10), "Separable CMA-ES": ("cma@qr", S5),
                "Cross-entropy method": ("cem@qr", S5), "Genetic algorithm": ("ga@qr", S5), "PPO + OpenAI-ES": ("ppo_es@qr", S10),
                "PPO + separable CMA-ES": ("ppo_cma@qr", S5), "PPO + cross-entropy method": ("ppo_cem@qr", S5),
                "PPO + genetic algorithm": ("ppo_ga@qr", S5), "A2C + OpenAI-ES": ("a2c_es@qr", S5)}
        STAGE_A = list(CAND)
        CAND.update({"A2C + separable CMA-ES": ("a2c_cma@qr", S5), "A2C + cross-entropy method": ("a2c_cem@qr", S5),
                     "A2C + genetic algorithm": ("a2c_ga@qr", S5), "A2C + ARS": ("a2c_ars@qr", S5),
                     "A2C + SNES": ("a2c_snes@qr", S5), "Double DQN + OpenAI-ES": ("dqn_es@qr", S5),
                     "Double DQN + separable CMA-ES": ("dqn_cma@qr", S5), "Double DQN + cross-entropy method": ("dqn_cem@qr", S5),
                     "Double DQN + genetic algorithm": ("dqn_ga@qr", S5), "Double DQN + ARS": ("dqn_ars@qr", S5),
                     "Double DQN + SNES": ("dqn_snes@qr", S5), "ARS": ("ars@qr", S5), "SNES": ("snes@qr", S5),
                     "PPO + ARS": ("ppo_ars@qr", S5), "PPO + SNES": ("ppo_snes@qr", S5)})
        STAGE_B = list(CAND)
        CAND.update({"PPO, matched compute": ("stack@qr_it200", S5), "PPO, residual simulator": ("stack@qrr", S5),
                     "Adversarial BRACE": ("brace@qrr", S5), "Cross-simulator ensemble": ("a4@qrr", S5),
                     "Logistic-normal actor-critic (residual simulator)": ("lnac@qrr", S5), "TWAP": ("twap@qrr", [0]),
                     "TWAP with limit orders": ("twap_l1@qrr", [0]), "VWAP": ("vwap@qrr", [0]),
                     "Almgren-Chriss": ("ac_cal@qrr", [0]), "Best single expert": ("best_expert@qrr", [0]),
                     "PPO (residual simulator) + OpenAI-ES": ("ppo_es@qrr", S5), "BRACE + OpenAI-ES": ("brace_es@qrr", S5),
                     "Ensemble + OpenAI-ES": ("a4_es@qrr", S5), "PPO (matched compute) + OpenAI-ES": ("ppo_es@qr_it200", S5)})
        STAGE_C = list(CAND)
        CAND.update({"Almgren-Chriss + OpenAI-ES": ("ac_es@qr", S5), "Almgren-Chriss + separable CMA-ES": ("ac_cma@qr", S5),
                     "Almgren-Chriss + cross-entropy method": ("ac_cem@qr", S5),
                     "Almgren-Chriss + genetic algorithm": ("ac_ga@qr", S5), "Adaptive Almgren-Chriss (A11)": ("a11@qr", S5),
                     "Seed ensemble: A2C + genetic algorithm": ("ens_a2c_ga@qr", [0]),
                     "Seed ensemble: PPO + separable CMA-ES": ("ens_ppo_cma@qr", [0]),
                     "Seed ensemble: PPO (residual simulator) + OpenAI-ES": ("ens_ppo_es_qrr@qrr", [0]),
                     "Budget-aware Almgren-Chriss": ("ac_budget@qrr", [0])})
        SCHED = {"TWAP", "TWAP with limit orders", "VWAP", "Almgren-Chriss", "Best single expert", "Budget-aware Almgren-Chriss"}

        def sv(sets, pre, seeds, f):
            out = {}
            for sd in seeds:
                v = [f(pd.read_parquet(EP / st / f"{pre}_s{sd}.parquet", columns=["is_hs"]).is_hs.values.astype(np.float64))
                     for st in sets if (EP / st / f"{pre}_s{sd}.parquet").exists()]
                if len(v) == len(sets):
                    out[sd] = float(np.mean(v))
            return out
        kref = R["k_ref"]
        scores = {}
        for r in R["selection"]:
            pre, seeds = CAND[r["method"]]
            m, c = sv(["e12_val"], pre, seeds, np.mean), sv(["e12_val"], pre, seeds, cvar)
            sc = np.mean([m[k] + 10.0 * max(0.0, c[k] - kref) for k in m])
            scores[r["method"]] = sc
            chk(f"search|score|{r['method']}", sc, r["score"])
        sa = {k: v for k, v in scores.items() if k in STAGE_A}
        if min(sa, key=sa.get) != R.get("selected"):
            fails.append("search: stage-A selected method differs")
        sb = {k: v for k, v in scores.items() if k in STAGE_B}
        if len(sb) > len(sa) and min(sb, key=sb.get) != R.get("selected_b"):
            fails.append("search: stage-B selected method differs")
        sc_c = {k: v for k, v in scores.items() if k in STAGE_C}
        if len(sc_c) > len(sb) and min(sc_c, key=sc_c.get) != R.get("selected_c"):
            fails.append("search: stage-C (final of A-C) selected method differs")
        if len(scores) > len(sc_c):
            if min(scores, key=scores.get) != R.get("selected_d"):
                fails.append("search: stage-D selected method differs")
            lrn = {k: v for k, v in scores.items() if k not in SCHED}
            if min(lrn, key=lrn.get) != R.get("best_learned_d"):
                fails.append("search: stage-D best learned method differs")
        FRESH = {"fresh_stocks": ["n25_fresh_test"]}
        for sfx, key, other, sets_all in (("", "selected", "PPO", PRIMARY), ("_b", "selected_b", "PPO", PRIMARY),
                                          ("_c", "selected_c", "PPO", PRIMARY), ("_d", "selected_d", "PPO", PRIMARY),
                                          ("_d_fresh", "selected_d", "PPO", FRESH),
                                          ("_d_vs_ac", "best_learned_d", "Almgren-Chriss", FRESH)):
          if "confirmation" + sfx in R:
            pw, sw = CAND[R[key]]
            po, so = CAND[other]
            rows, ps = [], []
            for name, sets in sets_all.items():
                for col, f in (("mean cost", np.mean), ("CVaR", cvar)):
                    a, b = sv(sets, pw, sw, f), sv(sets, po, so, f)
                    a, b = np.array([a[k] for k in sorted(a)]), np.array([b[k] for k in sorted(b)])
                    if len(a) == 1 and len(b) == 1:   # two single policies: paired bootstrap over the common episodes
                        x = pd.read_parquet(EP / sets[0] / f"{pw}_s{sw[0]}.parquet", columns=["is_hs"]).is_hs.values.astype(np.float64)
                        y = pd.read_parquet(EP / sets[0] / f"{po}_s{so[0]}.parquet", columns=["is_hs"]).is_hs.values.astype(np.float64)
                        rng = np.random.default_rng(0)
                        idx = rng.integers(0, len(x), (NB, len(x)))
                        bd = np.array([f(x[i]) - f(y[i]) for i in idx])
                        d = float(f(x) - f(y))
                        lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))
                        p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
                    elif len(b) == 1:          # the other is one deterministic run: its value fixed, bootstrap of a's seeds
                        rng = np.random.default_rng(0)
                        aa = a[rng.integers(0, len(a), (NB, len(a)))].mean(1)
                        d = float(a.mean() - b[0])
                        lo, hi = float(np.percentile(aa - b[0], 2.5)), float(np.percentile(aa - b[0], 97.5))
                        p = float(ss.ttest_1samp(a, b[0]).pvalue)
                    elif len(a) == 1:          # schedule: value fixed, bootstrap of PPO's seeds, one-sample t-test
                        rng = np.random.default_rng(0)
                        bb = b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
                        d = float(a[0] - b.mean())
                        lo, hi = float(np.percentile(a[0] - bb, 2.5)), float(np.percentile(a[0] - bb, 97.5))
                        p = float(ss.ttest_1samp(b, a[0]).pvalue)
                    else:
                        d, lo, hi = bdiff(a, b)
                        p = float(ss.ttest_ind(a, b, equal_var=False).pvalue)
                    rows.append((name, col, d, lo, hi, p))
                    ps.append(p)
            rep2 = {(r["setting"], r["measure"]): r for r in R["confirmation" + sfx]["rows"]}
            nb = nn = 0
            for (name, col, d, lo, hi, p), q in zip(rows, holm(ps)):
                r = rep2[(name, col)]
                for x, y, t in ((d, r["diff"], "diff"), (lo, r["ci_lo"], "lo"), (hi, r["ci_hi"], "hi"), (q, r["p_holm"], "holm")):
                    chk(f"search{sfx}|confirm|{name}|{col}|{t}", x, y)
                nb += d < 0 and hi < 0 and q < 0.05
                nn += hi < MARGIN
            chk(f"search{sfx}|n_better", nb, R["confirmation" + sfx]["n_better"])
            chk(f"search{sfx}|n_not_worse", nn, R["confirmation" + sfx]["n_not_worse"])
    rep = [f"# Verification report (Nasdaq 2025 study)\n",
           f"Numbers recomputed independently from the episode files: {n}; mismatches: {len(fails)}.\n"]
    rep += [f"- MISMATCH {x}" for x in fails]
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "verification_report.md").write_text("\n".join(rep) + "\n")
    print(rep[1].strip())
    for x in fails[:20]:
        print("MISMATCH", x)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
