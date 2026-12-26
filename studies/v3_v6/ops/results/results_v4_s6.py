import json
from pathlib import Path
V3 = Path("/wd/users/s24124/brace_v3/out")
U = json.loads((V3 / "UB_results.json").read_text()); CC = json.loads((V3 / "UB_cpu_checks.json").read_text())
BE = json.loads((V3 / "UB_beyond_iex.json").read_text())
TK = ["IEX-25", "IEX-26", "NQ", "NQ-HO40", "BX", "PSX", "CHIX", "CRYPTO"]
def nd(t): return 2 if t == "CRYPTO" else 3
def f(x, n=2): return f"{x:.{n}f}"
def bey(t):
    v = U["tasks"][t]["beyond_record_share"]["TWAP"]
    return 100 * (v if v is not None else BE["tasks"][t]["beyond_record_share"])
L = ["## 6. UrgencyBench (PLAN_V6_benchmark): B1 and B3 supported, B2 and B4-B10 not", "",
"Plan 05e9e579 (21 Dec 16:15), hashed before any book of its five new venues was built; amendments 98bfe592, 9dfdd5bd,",
"06488050, b22f507f (21 Dec), 39c2b8b1 (22 Dec 06:13: GPU runs only after gate G3c; it failed for adaptive policies, so",
"no GPU run is used), 508fc2d7 (25 Dec 00:23: runs made on AVX-only CPUs set aside and made again; second results store),",
"9e005bab (25 Dec 17:49: one buy-side group of such runs left without a reference by the scan; scan corrected). Eight",
"tasks, three draws of 4,096 selling orders each (12,288), primary setting h = 0 with the extrapolation rule; 68 methods",
"(22 in Tier A with clones, 46 in Tier B) and the 14 AC schedules; stress settings flat / h60 / buy for TWAP, the AC",
"grid, TWAP + SNES and its clones. Day bootstrap, 10,000 resamples, seed 20261224. Results: out/UB_results.json,",
"out/UB_leaderboard.csv, bench/LEADERBOARD.md.", "",
"Completion: every run of every tier and setting (11,109 runs); Tier B complete on all tasks.", "",
f"CPU classes (out/UB_cpu_checks.json): {CC['runs_set_aside_total']} runs made on AVX-only nodes (n101-n112, Xeon E5-2630)",
f"were set aside (quarantined, not deleted) and made again on AVX2/AVX-512 nodes: {CC['amend6_quarantine_round1']['moved']} after scan 2,",
f"{CC['amend6_quarantine_round2']['moved']} after scan 3 (3 runs of a paused job on n108 + 1 clone), {CC['amend7_quarantine_round3']['moved']} under amendment 7 (NQ-HO40 buy rp_ho).",
f"Final scan: {CC['scan4_final']['runs']:,} stored runs, all within one float32 step of their draw's reference, no",
"disagreement with a logged host, no group without a reference. Check on n108 (G3d): TWAP and the overlay within",
f"1e-4 hs per order; the overlay's clone off by up to {CC['G3d_n108_vs_stored_IEX25_rp_u25']['cloneG:ov_twap_snes_s0']['max_abs_cost_diff_hs']:.2f} hs, {CC['G3d_n108_vs_stored_IEX25_rp_u25']['cloneG:ov_twap_snes_s0']['orders_diff_gt_1e-3']:,} of 4,096 orders beyond 1e-3 hs.",
"One run behind B1-B10 (CRYPTO a14 core) was among those set aside and was made again before scoring.", "",
"TWAP + SNES on every task (mean / CVaR95 in hs; D with its 95% interval):", "",
"| Task | TWAP | Lowest-CVaR schedule | TWAP + SNES | Clones CVaR95 | D | Beyond record (TWAP) | Tests |",
"|---|---|---|---|---|---|---|---|"]
TESTS = {"IEX-25": "S1, S2 supported (V4C)", "IEX-26": "R1 supported (V4B)", "NQ": "N1, N2 not supported (V5)"}
for k, v in U["tests_B"].items():
    TESTS[v["task"]] = (TESTS.get(v["task"], "") + (", " if v["task"] in TESTS else "") + f"{k} {'supported' if v['supported'] else 'not'}")
for t in TK:
    p = U["tasks"][t]["primary"]; M = p["methods"]; o, w, c = M["ov_twap_snes"], M["twap@qrr"], M["ov_twap_snes clone"]; b = p["best_schedule_by_cvar"]
    L.append(f"| {t} | {f(w['mean'])} / {f(w['cvar95'])} | {b}: {f(M[b]['mean'])} / {f(M[b]['cvar95'])} | {f(o['mean'])} / {f(o['cvar95'])} | "
             f"{f(c['cvar95'])} | {f(o['D'], nd(t))} [{f(o['D_ci95'][0], nd(t))}, {f(o['D_ci95'][1], nd(t))}] | {bey(t):.1f}% | {TESTS.get(t, '')} |")
L += ["", "Tests B1-B10 (Holm over ten):", "", "| Test | Task | Statistic | Holm p | Outcome |", "|---|---|---|---|---|"]
for k, v in U["tests_B"].items():
    t = v["task"]
    st = (f"D = {f(v['D'], nd(t))} [{f(v['ci95'][0], nd(t))}, {f(v['ci95'][1], nd(t))}]" if "D" in v else f"CVaR95 {f(v['policy_cvar'])} vs TWAP {f(v['comparator_cvar'])}")
    pv = v["p_holm"]; ps = "< 0.0001" if pv < 1e-4 else f"{pv:.3f}" if pv < 0.1 else f"{pv:.2f}"
    L.append(f"| {k} | {t} | {st} | {ps} | {'**supported**' if v['supported'] else 'not supported'} |")
allm = sorted({k for t in TK for k in U["tasks"][t]["primary"]["methods"] if not k.endswith(" clone") and not k.startswith(("ac:", "acc:"))})
below = {t: [k for k in allm if U["tasks"][t]["primary"]["methods"][k]["D_ci95"][1] < 0] for t in TK}
L += ["", "Reading fixed in the plan: the result is called venue-dependent if TWAP + SNES is below the frontier on fewer than",
"half of the tasks. It is below on exactly four of eight (IEX-25, IEX-26, BX, PSX), so that sentence does not apply. Below",
"TWAP's tail only on IEX (where it was trained); on BX and PSX below the frontier through a lower mean at TWAP's tail; on",
"NQ, NQ-HO40, CHIX and CRYPTO not below.", "",
"Leaderboard (descriptive, intervals not corrected across the 544 method-task cells): methods below the frontier per task:"]
L += ["; ".join(f"{t} {len(below[t])}" + (f" ({', '.join(below[t])})" if below[t] else "") for t in TK) + "."]
L += ["Clones below the frontier: TWAP + SNES's on IEX-25, IEX-26, NQ, NQ-HO40, BX, PSX (D -0.058 to -0.000); MOPO's on",
"IEX-25, IEX-26, NQ, NQ-HO40, BX (D -0.41 to -0.06; MOPO itself below on none): deterministic paths outside the AC family.", "",
"Stress settings (descriptive; TWAP + SNES D [95%]):", "", "| Task | flat | h60 | buy |", "|---|---|---|---|"]
for t in TK:
    S = U["tasks"][t]["stress"]; cells = []
    for s in ("flat", "h60", "buy"):
        o = S[s]["methods"]["ov_twap_snes"]; d = f"{f(o['D'], nd(t))} [{f(o['D_ci95'][0], nd(t))}, {f(o['D_ci95'][1], nd(t))}]"
        cells.append(f"**{d}**" if o["D_ci95"][1] < 0 else d)
    L.append(f"| {t} | " + " | ".join(cells) + " |")
L += ["", "Below the frontier (bold) in 11 of 24: all three settings on IEX-25, BX, PSX; flat and buy on IEX-26; none on NQ,",
"NQ-HO40, CHIX, CRYPTO. CHIX: no order reaches beyond the recorded book, so flat equals the primary setting."]
CR = json.loads((V3 / "UB_counts_repair.json").read_text()); IG = json.loads((V3 / "UB_integrity.json").read_text())
LR = json.loads((V3 / "UB_lnac_replacement.json").read_text())
repl = {k + ".parquet" for k in LR["runs"]}
keep = {k: v for k, v in CR["runs"].items() if k not in repl}
ex = sum(v.get("exact", False) for v in keep.values()); wi = sum(v["status"] == "reproduces" and not v.get("exact", False) for v in keep.values())
f32 = [v for v in keep.values() if v["status"] == "reproduces to float32 resolution"]
L += ["", f"Integrity (out/UB_integrity.json): all {IG['files']:,} stored files pass ({len(IG['failed'])} failed): they decode, have 4,096 rows,",
"finite costs, the right names and their counts. The counts.json of 188 runs had names on the GlusterFS brick that is down;",
f"those runs were made again (out/UB_counts_repair.json): {ex} reproduce the stored runs exactly, {wi} within 1e-3 hs per order,",
f"{len(f32)} CRYPTO runs to float32 resolution only (at most {max(v['max_abs_cost_diff_hs'] for v in f32):.4f} hs on at most {max(v['orders_diff_gt_1e-3'] for v in f32)} orders; costs up to",
f"{max(v['max_abs_cost_hs'] for v in f32):,.0f} hs; holdings within 1e-5; CVaR95 equal); their counts are in the fallback store. POV (NQ rp_nqb s0)",
"changed 1 order of 4,096 across CPU types and reproduced exactly on its own type. LNAC (Tier B, a recurrent policy with an",
"argmax over price levels) depends on the CPU model: re-runs of 3 of its runs on other models moved their means by up to",
"0.86 hs. Two LNAC runs (IEX-26 rp_fresh3 s0, NQ rp_nq s3; no logged host, no readable counts) were not reproduced on any of",
"four CPU families (Haswell, Broadwell, Skylake-SP, Ice Lake) and were replaced by re-runs on which three families agree",
"(stored means 16.43 and 10.46 -> 15.87 and 10.20; originals kept, out/UB_lnac_replacement.json); IEX-26 and NQ were",
"re-scored and only their LNAC entries changed (tests unchanged). Amendment 2's absolute 1e-3 hs tolerance is below float32",
"resolution for CRYPTO costs; this is reported, not changed."]
print("\n".join(L))
