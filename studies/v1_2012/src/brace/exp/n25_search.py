"""Nasdaq 2025 study, part 2: method search as fixed in configs/n25_search.yaml (BRACE_ROOT=../BRACE_N25).

  python -m brace.exp.n25_search       -> results/n25_search/summary.json and CSV tables
Selection on the validation day only; the selected method is then compared with PPO on the test day, the out-of-time
days and the held-out stocks with the statistics of part 1 (brace.exp.n25_analysis).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from brace.exp import n25 as N
from brace.exp import n25_analysis as A
from brace.utils.common import RESULTS, save_json

OUT = RESULTS / "n25_search"
S10, S5 = N.S10, N.S5
# name -> (run id prefix, seeds, family of approach)
CAND = {"PPO": ("stack@qr", S10, "deep RL"), "A2C": ("a2c@qr", S5, "deep RL"), "Double DQN": ("ddqn_place@qr", S5, "deep RL"),
        "Logistic-normal actor-critic": ("lnac@qr", S5, "deep RL"),
        "OpenAI-ES": ("es@qr", S10, "evolution"), "Separable CMA-ES": ("cma@qr", S5, "evolution"),
        "Cross-entropy method": ("cem@qr", S5, "evolution"), "Genetic algorithm": ("ga@qr", S5, "evolution"),
        "PPO + OpenAI-ES": ("ppo_es@qr", S10, "combination"), "PPO + separable CMA-ES": ("ppo_cma@qr", S5, "combination"),
        "PPO + cross-entropy method": ("ppo_cem@qr", S5, "combination"), "PPO + genetic algorithm": ("ppo_ga@qr", S5, "combination"),
        "A2C + OpenAI-ES": ("a2c_es@qr", S5, "combination")}
STAGE_A = list(CAND)
# stage B (configs/n25_search.yaml, stage_b, fixed 2026-11-12 19:55): the rest of the grid, ARS and SNES
CAND_B = {"A2C + separable CMA-ES": ("a2c_cma@qr", S5, "combination"), "A2C + cross-entropy method": ("a2c_cem@qr", S5, "combination"),
          "A2C + genetic algorithm": ("a2c_ga@qr", S5, "combination"), "A2C + ARS": ("a2c_ars@qr", S5, "combination"),
          "A2C + SNES": ("a2c_snes@qr", S5, "combination"), "Double DQN + OpenAI-ES": ("dqn_es@qr", S5, "combination"),
          "Double DQN + separable CMA-ES": ("dqn_cma@qr", S5, "combination"),
          "Double DQN + cross-entropy method": ("dqn_cem@qr", S5, "combination"),
          "Double DQN + genetic algorithm": ("dqn_ga@qr", S5, "combination"), "Double DQN + ARS": ("dqn_ars@qr", S5, "combination"),
          "Double DQN + SNES": ("dqn_snes@qr", S5, "combination"), "ARS": ("ars@qr", S5, "evolution"),
          "SNES": ("snes@qr", S5, "evolution"), "PPO + ARS": ("ppo_ars@qr", S5, "combination"),
          "PPO + SNES": ("ppo_snes@qr", S5, "combination")}
CAND.update(CAND_B)
STAGE_B = list(CAND)
# stage C (stage_c, fixed 21:10): every part-1 method not yet a candidate, and OpenAI-ES on the robust part-1 bases
CAND_C = {"PPO, matched compute": ("stack@qr_it200", S5, "deep RL"), "PPO, residual simulator": ("stack@qrr", S5, "deep RL"),
          "Adversarial BRACE": ("brace@qrr", S5, "deep RL"), "Cross-simulator ensemble": ("a4@qrr", S5, "deep RL"),
          "Logistic-normal actor-critic (residual simulator)": ("lnac@qrr", S5, "deep RL"),
          "TWAP": ("twap@qrr", [0], "schedule"), "TWAP with limit orders": ("twap_l1@qrr", [0], "schedule"),
          "VWAP": ("vwap@qrr", [0], "schedule"), "Almgren-Chriss": ("ac_cal@qrr", [0], "schedule"),
          "Best single expert": ("best_expert@qrr", [0], "schedule"),
          "PPO (residual simulator) + OpenAI-ES": ("ppo_es@qrr", S5, "combination"),
          "BRACE + OpenAI-ES": ("brace_es@qrr", S5, "combination"),
          "Ensemble + OpenAI-ES": ("a4_es@qrr", S5, "combination"),
          "PPO (matched compute) + OpenAI-ES": ("ppo_es@qr_it200", S5, "combination")}
CAND.update(CAND_C)
STAGE_C = list(CAND)
# stage D (stage_d, fixed 2026-11-13 06:10, after stages A-C were known; decisive check on fresh stocks)
CAND_D = {"Almgren-Chriss + OpenAI-ES": ("ac_es@qr", S5, "schedule + evolution"),
          "Almgren-Chriss + separable CMA-ES": ("ac_cma@qr", S5, "schedule + evolution"),
          "Almgren-Chriss + cross-entropy method": ("ac_cem@qr", S5, "schedule + evolution"),
          "Almgren-Chriss + genetic algorithm": ("ac_ga@qr", S5, "schedule + evolution"),
          "Adaptive Almgren-Chriss (A11)": ("a11@qr", S5, "adaptive schedule"),
          "Seed ensemble: A2C + genetic algorithm": ("ens_a2c_ga@qr", [0], "seed ensemble"),
          "Seed ensemble: PPO + separable CMA-ES": ("ens_ppo_cma@qr", [0], "seed ensemble"),
          "Seed ensemble: PPO (residual simulator) + OpenAI-ES": ("ens_ppo_es_qrr@qrr", [0], "seed ensemble"),
          "Budget-aware Almgren-Chriss": ("ac_budget@qrr", [0], "schedule")}
CAND.update(CAND_D)
FRESH = {"fresh_stocks": ["n25_fresh_test"]}
RHO = 10.0


def values(set_names, prefix, seeds, f):
    out = {}
    for s in seeds:
        v = []
        for st in set_names:
            d = A.load(st, f"{prefix}_s{s}", cols=("is_hs",))
            if d is not None:
                v.append(f(d.is_hs.values))
        if len(v) == len(set_names):
            out[s] = float(np.mean(v))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    k_ref = A.kappa_range()["k_ref"]
    res = {"k_ref": k_ref, "missing": []}
    # ---- selection on the validation day
    rows = []
    for name, (pre, seeds, fam) in CAND.items():
        m = values([N.SELECT_SET], pre, seeds, np.mean)
        c = values([N.SELECT_SET], pre, seeds, A.cvar)
        if len(m) < len(seeds):
            res["missing"] += [f"{N.SELECT_SET}/{pre}_s{s}" for s in seeds if s not in m]
        if not m:
            continue
        sc = [m[s] + RHO * max(0.0, c[s] - k_ref) for s in m]
        sm, slo, shi = A.boot_mean(sc)
        stage = "A" if name in STAGE_A else ("B" if name in STAGE_B else ("C" if name in STAGE_C else "D"))
        rows.append({"method": name, "approach": fam, "stage": stage, "n_seeds": len(m),
                     "val_mean_hs": float(np.mean(list(m.values()))),
                     "val_cvar_hs": float(np.mean(list(c.values()))), "score": sm, "score_lo": slo, "score_hi": shi})
    Sel = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    Sel["rank"] = np.arange(1, len(Sel) + 1)
    Sel.to_csv(OUT / "selection.csv", index=False)
    res["selection"] = Sel.to_dict("records")
    if not len(Sel):
        save_json(res, OUT / "summary.json")
        return res
    # stage A: the rule over the 13 candidates registered at 13:00; stage B: the same rule over all candidates
    win = Sel[Sel.stage == "A"].iloc[0].method
    res["selected"] = win
    if (Sel.stage == "B").any():
        res["selected_b"] = Sel[Sel.stage.isin(["A", "B"])].iloc[0].method
    if (Sel.stage == "C").any():
        res["selected_c"] = Sel[Sel.stage.isin(["A", "B", "C"])].iloc[0].method   # final answer of stages A-C
    if (Sel.stage == "D").any():
        res["selected_d"] = Sel.iloc[0].method              # stage D: the rule over every candidate of A-D
        learned = Sel[Sel.approach != "schedule"]
        res["best_learned_d"] = learned.iloc[0].method if len(learned) else None
    res.update(confirm(win, ""))
    for sfx in ("_b", "_c", "_d"):
        if "selected" + sfx in res:
            res.update(confirm(res["selected" + sfx], sfx))
    if "selected_d" in res:                                  # decisive stage-D checks on the fresh stocks
        res.update(confirm(res["selected_d"], "_d_fresh", sets=FRESH, other="PPO", need=2))
        if res.get("best_learned_d"):
            res.update(confirm(res["best_learned_d"], "_d_vs_ac", sets=FRESH, other="Almgren-Chriss", need=2))
    descriptive(res)
    save_json(res, OUT / "summary.json")
    print(f"n25 search: {len(Sel)} candidates ranked; stage A selected {win} (claim {res.get('claim_supported')}); "
          f"stage B selected {res.get('selected_b')} (claim {res.get('claim_supported_b')}); "
          f"stage C selected {res.get('selected_c')} (claim {res.get('claim_supported_c')}); "
          f"stage D selected {res.get('selected_d')} (claim {res.get('claim_supported_d')}, fresh stocks "
          f"{res.get('claim_supported_d_fresh')}); best learned {res.get('best_learned_d')} vs Almgren-Chriss on fresh "
          f"stocks: {res.get('confirmation_d_vs_ac', {}).get('n_better')} better / {res.get('confirmation_d_vs_ac', {}).get('n_worse')} worse")
    return res


def paired_episode_test(win, other, sets, f, n=A.NB):
    """Two single deterministic policies (stage D): paired bootstrap over the common episodes of one set (CRN)."""
    (pw, sw, _), (po, so, _) = CAND[win], CAND[other]
    x = A.load(sets[0], f"{pw}_s{sw[0]}", cols=("is_hs",)).is_hs.values.astype(np.float64)
    y = A.load(sets[0], f"{po}_s{so[0]}", cols=("is_hs",)).is_hs.values.astype(np.float64)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (n, len(x)))
    bd = np.array([f(x[i]) - f(y[i]) for i in idx])
    d = float(f(x) - f(y))
    lo, hi = (float(v) for v in np.percentile(bd, [2.5, 97.5]))
    p = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
    return d, lo, hi, p


def confirm(win, sfx, sets=None, other="PPO", need=6):
    """Selected method against PPO: 6 comparisons (test day, later months, held-out stocks x mean cost, CVaR), Holm.
    Stage D also uses it on the fresh stocks (sets=FRESH, 2 comparisons) and against Almgren-Chriss (other=...)."""
    res = {}
    pw, sw, _ = CAND[win]
    pp, sp, _ = CAND[other]
    comp = []
    for name, sets_ in (sets or A.PRIMARY).items():
        for f, measure in ((np.mean, "mean cost"), (A.cvar, "CVaR")):
            a, b = values(sets_, pw, sw, f), values(sets_, pp, sp, f)
            a, b = np.array([a[s] for s in sorted(a)]), np.array([b[s] for s in sorted(b)])
            if len(a) < 1 or len(b) < 1 or (len(a) == 1 and len(b) == 1 and len(sets_) > 1):
                continue
            if len(a) == 1 and len(b) == 1:    # two single policies: paired bootstrap over common episodes (stage_d)
                d, lo, hi, p = paired_episode_test(win, other, sets_, f)
            elif len(b) == 1:                  # the other is one deterministic run: its value is fixed (stage_d)
                rng = np.random.default_rng(0)
                aa = a[rng.integers(0, len(a), (A.NB if hasattr(A, "NB") else 5000, len(a)))].mean(1)
                d = float(a.mean() - b[0])
                lo, hi = (float(x) for x in np.percentile(aa - b[0], [2.5, 97.5]))
                from scipy import stats as _ss
                p = float(_ss.ttest_1samp(a, b[0]).pvalue)
            elif len(b) < 2:
                continue
            elif len(a) == 1:                  # a schedule: one deterministic run, its value treated as fixed (stage_c)
                rng = np.random.default_rng(0)
                bb = b[rng.integers(0, len(b), (A.NB if hasattr(A, "NB") else 5000, len(b)))].mean(1)
                d = float(a[0] - b.mean())
                lo, hi = (float(x) for x in np.percentile(a[0] - bb, [2.5, 97.5]))
                from scipy import stats as _ss
                p = float(_ss.ttest_1samp(b, a[0]).pvalue)
            else:
                d, lo, hi = A.boot_diff(a, b)
                _, p = A.ST.welch(a, b)
            comp.append({"setting": name, "measure": measure, "ref": win, "other": other, "n_ref": len(a), "n_other": len(b),
                         "ref_mean": float(a.mean()), "other_mean": float(b.mean()), "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "welch_p": float(p)})
    C = pd.DataFrame(comp)
    if len(C):
        C["p_holm"] = A.ST.holm(C.welch_p.values)
        C["better"] = (C["diff"] < 0) & (C.ci_hi < 0) & (C.p_holm < 0.05)
        C["not_worse"] = C.ci_hi < A.MARGIN
        C["worse"] = (C["diff"] > 0) & (C.ci_lo > 0) & (C.p_holm < 0.05)
        C.to_csv(OUT / f"confirmation{sfx}.csv", index=False)
        res["confirmation" + sfx] = {"rows": C.to_dict("records"), "n": len(C), "n_better": int(C.better.sum()),
                                     "n_not_worse": int(C.not_worse.sum()), "n_worse": int(C.worse.sum())}
        if need == 6:
            res["claim_supported" + sfx] = bool(win != other and len(C) == 6 and C.better.sum() >= 3 and C.not_worse.all())
        else:                                  # fresh stocks (2 comparisons): better on at least 1, not worse on both
            res["claim_supported" + sfx] = bool(win != other and len(C) == need and C.better.sum() >= 1 and C.not_worse.all())
    return res


def descriptive(res):
    # ---- every candidate everywhere (descriptive)
    sets = {**{k: v for k, v in A.PRIMARY.items()}, **{s: [s] for s in N.UNSEEN_SETS + N.SHIFT_SETS}, **FRESH,
            **{f"d_{s}": [f"d_{s}"] for s in N.STRESS_SETS}}
    D = []
    for name, (pre, seeds, fam) in CAND.items():
        for st, ss in sets.items():
            m, c = values(ss, pre, seeds, np.mean), values(ss, pre, seeds, A.cvar)
            if not m:
                continue
            mm, mlo, mhi = A.boot_mean(list(m.values()))
            cm, clo, chi = A.boot_mean(list(c.values()))
            D.append({"method": name, "approach": fam, "setting": st, "n_seeds": len(m), "mean_hs": mm, "mean_lo": mlo,
                      "mean_hi": mhi, "cvar_hs": cm, "cvar_lo": clo, "cvar_hi": chi})
    D = pd.DataFrame(D)
    D.to_csv(OUT / "all_candidates.csv", index=False)
    res["all_candidates"] = D.to_dict("records")
    # ---- risk-budget grid (seeds that have it)
    for key, st in (("risk_budget", "e8"), ("risk_budget_d", "d_e8")):    # d_e8: stage-D grid, all on the B200
        rb = []
        for name, (pre, seeds, fam) in CAND.items():
            fr = []
            for s in seeds:
                d = A.load(st, f"{pre}_s{s}", cols=("is_hs", "kappa"))
                if d is None or d.kappa.nunique() < 5:
                    continue
                fr.append(float(np.mean([A.ST.cvar_upper_bound(x.is_hs.values, A.ALPHA, n=1000) <= k
                                         for k, x in d.groupby(d.kappa.round(4))])))
            if fr:
                rb.append({"method": name, "n_seeds": len(fr), "fraction_mean": float(np.mean(fr)), "per_seed": fr})
        res[key] = rb
    # risk-budget curve of the stage-D grid (realised CVaR per budget level, mean over seeds)
    cur = []
    for name, (pre, seeds, fam) in CAND.items():
        for s in seeds:
            d = A.load("d_e8", f"{pre}_s{s}", cols=("is_hs", "kappa"))
            if d is None:
                continue
            for k, x in d.groupby(d.kappa.round(4)):
                cur.append({"method": name, "seed": s, "kappa": float(k), "mean_hs": float(x.is_hs.mean()),
                            "cvar_hs": float(A.cvar(x.is_hs.values)),
                            "cvar_ub": float(A.ST.cvar_upper_bound(x.is_hs.values, A.ALPHA, n=1000))})
    if cur:
        Cu = pd.DataFrame(cur).groupby(["method", "kappa"]).mean(numeric_only=True).reset_index()
        Cu.to_csv(OUT / "risk_budget_curve_d.csv", index=False)
        res["risk_budget_curve_d"] = Cu.to_dict("records")


if __name__ == "__main__":
    main()
