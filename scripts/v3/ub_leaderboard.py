"""UrgencyBench v1: bench/LEADERBOARD.md from out/UB_results.json (ub_score.py).

  python ub_leaderboard.py [UB_results.json] [LEADERBOARD.md]

Levels only (mean, CVaR95, frontier regret D with its day-bootstrap 95% interval, the clone's CVaR95), per task, ranked by
D. A method is "below the frontier" on a task only if D's whole interval is below 0 (PLAN_V6). Overlap cells are flagged.
"""
import json
import sys
from pathlib import Path

from ub_registry import TASKS, V3
from ub_score import LABEL

ORDER = list(TASKS)


def lab(k):
    base = k.replace(" clone", "")
    s = LABEL.get(base, base.replace("ac:", "AC kT=").replace("acc:", "AC (continuous) kT="))
    return s + (" (clone)" if k.endswith(" clone") else "")


def f2(x):
    return "" if x is None else f"{x:.2f}"


def fd(x, t):
    """D: 3 decimals (often a few thousandths of a half-spread), 2 on CRYPTO."""
    return f"{x:.{2 if t == 'CRYPTO' else 3}f}"


def beyond(r, t, who):
    """Beyond-record share; the IEX tasks reuse V4B/V4C TWAP and overlay runs that did not log it: TWAP was re-run on the
    same draws for the count (out/UB_beyond_iex.json); the overlay's is not available there."""
    v = r["beyond_record_share"][who]
    if v is None and who == "TWAP":
        f = V3 / "out/UB_beyond_iex.json"
        if f.exists():
            v = json.loads(f.read_text())["tasks"].get(t, {}).get("beyond_record_share")
    return "n/a" if v is None else f"{100 * v:.1f}%"


def main(src=V3 / "out/UB_results.json", dst=V3 / "bench/LEADERBOARD.md"):
    R = json.loads(Path(src).read_text())
    T = R["tasks"]
    L = ["# UrgencyBench v1: reference leaderboard", "",
         f"Generated from `{Path(src).name}` by `ub_leaderboard.py` ({R['plan']}; day bootstrap, {R['resamples']:,} "
         f"resamples, seed {R['seed']}). Primary setting: selling, refill h = 0, extrapolation rule beyond the ten "
         "recorded levels. Costs in half-spreads (hs). D: frontier regret against TWAP and the 14 AC schedules "
         "(lower is better; negative = cheaper than urgency at the same CVaR95). **Bold D**: the whole 95% interval is "
         "below 0 (below the frontier). Clone: the speed-matched deterministic schedule of the same runs (a schedule, so a "
         "clone below the frontier means a deterministic path outside the AC family beats it).", ""]
    # summary
    L += ["## Summary", "", "| Task | Venue | Assets | Days | Orders | Policies scored (with the 14 AC schedules) | Methods below the frontier | "
          "Clones below the frontier | Tier A | Tier B | Overlap |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in ORDER:
        r = T.get(t)
        if not r:
            continue
        c = r["completion"]
        p = r.get("primary")
        meth = {k: v for k, v in p["methods"].items() if not k.endswith(" clone")} if p else {}
        nb = [lab(k) for k, v in meth.items() if v["D_ci95"][1] < 0]
        cb = [lab(k) for k, v in p["methods"].items() if k.endswith(" clone") and v["D_ci95"][1] < 0] if p else []
        nm = len(meth)
        L.append(f"| {t} | {r['venue']} | {r['assets']} | {p['days'] if p else ''} | {p['orders'] if p else ''} | {nm} | "
                 f"{(str(len(nb)) + (': ' + ', '.join(nb) if nb else '')) if p else ''} | "
                 f"{(str(len(cb)) + (': ' + ', '.join(cb) if cb else '')) if p else ''} | "
                 f"{c['A'][0]}/{c['A'][1]} | {c['B'][0]}/{c['B'][1]} | {r['overlap'] or ''} |")
    L.append("")
    # tests
    if R.get("tests_B"):
        L += ["## Tests B1-B10 (TWAP + SNES; fixed in PLAN_V6 before any benchmark run; Holm over the tests run)", "",
              "| Test | Task | Claim | Statistic | Holm p | Supported |", "|---|---|---|---|---|---|"]
        for k, v in R["tests_B"].items():
            t_ = v["task"]
            st = (f"D = {fd(v['D'], t_)} [{fd(v['ci95'][0], t_)}, {fd(v['ci95'][1], t_)}]" if "D" in v else
                  f"CVaR95 {v['policy_cvar']:.2f} vs TWAP {v['comparator_cvar']:.2f}")
            L.append(f"| {k} | {v['task']} | {v['claim']} | {st} | {v.get('p_holm', float('nan')):.4f} | "
                     f"{'yes' if v.get('supported') else 'no'} |")
        L.append("")
    # per task
    for t in ORDER:
        r = T.get(t)
        if not r or "primary" not in r:
            continue
        p = r["primary"]
        M = p["methods"]
        L += [f"## {t}: {r['venue']}, {r['assets']} assets, {p['days']} days, {p['orders']:,} orders"
              + (f" (overlap: {r['overlap']})" if r["overlap"] else ""), "",
              f"Best schedule by CVaR95: {lab(p['best_schedule_by_cvar'])}. Share of market orders reaching beyond "
              f"the ten recorded levels: TWAP {beyond(r, t, 'TWAP')}, TWAP + SNES {beyond(r, t, 'TWAP + SNES')}.", "",
              "| Rank | Method | Runs | Mean | CVaR95 | D [95% interval] | Clone mean | Clone CVaR95 | Clone D [95% interval] |",
              "|---|---|---|---|---|---|---|---|---|"]
        keys = sorted((k for k in M if not k.endswith(" clone")), key=lambda k: M[k]["D"])
        for i, k in enumerate(keys, 1):
            v = M[k]
            d = f"{fd(v['D'], t)} [{fd(v['D_ci95'][0], t)}, {fd(v['D_ci95'][1], t)}]"
            d = f"**{d}**" if v["D_ci95"][1] < 0 else d
            c = M.get(k + " clone")
            cd = "" if c is None else f"{fd(c['D'], t)} [{fd(c['D_ci95'][0], t)}, {fd(c['D_ci95'][1], t)}]"
            cd = f"**{cd}**" if c is not None and c["D_ci95"][1] < 0 else cd
            L.append(f"| {i} | {lab(k)} | {v['runs']} | {v['mean']:.2f} | {v['cvar95']:.2f} | {d} | "
                     f"{f2(c['mean'] if c else None)} | {f2(c['cvar95'] if c else None)} | {cd} |")
        L.append("")
        st = r.get("stress", {})
        if st:
            L += [f"Stress settings ({t}; TWAP, schedules, TWAP + SNES and clones):", "",
                  "| Setting | TWAP mean | TWAP CVaR95 | Best schedule (CVaR95) | TWAP + SNES mean | TWAP + SNES CVaR95 | D |",
                  "|---|---|---|---|---|---|---|"]
            for s, a in st.items():
                m, b = a["methods"], a["best_schedule_by_cvar"]
                o = m["ov_twap_snes"]
                L.append(f"| {s} | {m['twap@qrr']['mean']:.2f} | {m['twap@qrr']['cvar95']:.2f} | {lab(b)} "
                         f"({m[b]['cvar95']:.2f}) | {o['mean']:.2f} | {o['cvar95']:.2f} | {fd(o['D'], t)} "
                         f"[{fd(o['D_ci95'][0], t)}, {fd(o['D_ci95'][1], t)}] |")
            L.append("")
    L += ["## Notes", "",
          "- Reproduction across CPU types (amendment 2): per-order costs agree within 1e-3 hs and holdings within 1e-5. On "
          "CRYPTO, whose costs reach about 7e4 hs, float32 cannot resolve 1e-3 hs: re-runs on another CPU type agree to "
          "float32 resolution (a few orders by up to 0.008 hs; same CVaR95). A rule-based schedule (POV) changed one of "
          "4,096 orders across CPU types in one re-run.",
          "- LNAC (Tier B; a recurrent policy whose action takes an argmax over price levels) depends on the CPU model: "
          "re-runs of three of its runs on other CPU models moved their means by up to 0.86 hs. Two runs with no logged host "
          "were not reproduced on any of four CPU families and were replaced by re-runs on which three families agree "
          "(out/UB_lnac_replacement.json). LNAC is above the frontier on every equity task either way.",
          "- Runs made on CPUs without AVX2 were set aside and made again (amendments 6, 7; out/UB_cpu_checks.json).", ""]
    Path(dst).write_text("\n".join(L) + "\n")
    print(f"wrote {dst}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(Path(x) for x in a))
