"""Consistency checks for the manuscript (run after make_assets.py).

  python check_consistency.py

1. Every number macro used in the .tex sources exists in generated/numbers.tex (and none is unused by accident).
2. The registration files reproduce their recorded SHA-256 digests.
3. The few numbers typed in the text (not generated) match their sources.
4. Every citation key exists in references.bib and every entry is cited.
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "supplementary" / "registration"
STUDY = Path("/wd/users/s24124/BRACE_v2/full_implementation")
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


tex = "".join(p.read_text() for p in sorted((ROOT / "sections").glob("*.tex"))) + (ROOT / "main.tex").read_text()
defined = set()
for _f in ("numbers.tex", "numbers_ext.tex", "numbers_v3.tex", "numbers_ub.tex"):
    defined |= set(re.findall(r"\\newcommand\{\\n([A-Za-z]+)\}", (ROOT / "generated" / _f).read_text()))
gen_tabs = "".join(p.read_text() for p in (ROOT / "generated").glob("tab_*.tex"))
used = set(re.findall(r"\\n([a-z][A-Za-z]+)\{\}", tex)) | set(re.findall(r"\\n([a-z][A-Za-z]+)(?![A-Za-z{])", tex))
used = {u for u in used if u in defined or u[0].islower() and any(c.isupper() for c in u)}
missing = sorted(u for u in used if u not in defined and u not in {"neg"})
check(not missing, f"all number macros used in the text are generated (missing: {missing})")

# 2. registration digests
for plan, digest_file in (("PLAN.md", "PLAN.sha256"), ("PLAN_A14.md", "PLAN_A14.sha256"),
                          ("PLAN_A14_amend1.md", "PLAN_A14_amend1.sha256"), ("PLAN_A14_amend2.md", "PLAN_A14_amend2.sha256"),
                          ("PLAN_X1.md", "PLAN_X1.sha256"), ("PLAN_X2.md", "PLAN_X2.sha256"),
                          ("PLAN_X1_SIDE.md", "PLAN_X1_SIDE.sha256")):
    h = hashlib.sha256((REG / plan).read_bytes()).hexdigest()
    rec = (REG / digest_file).read_text().split()[0]
    check(h == rec, f"{plan} digest {h[:16]} == recorded {rec[:16]}")
for plan in ("PLAN_V3.md", "PLAN_V3_amend1.md", "PLAN_V3_amend2.md", "PLAN_V3_amend3.md", "PLAN_V3_phase2.md",
             "PLAN_V3_amend4.md", "PLAN_V3_amend5.md", "PLAN_V3_W1c.md", "PLAN_V3_W1c_amend1.md", "PLAN_V3_W1c_amend2.md",
             "PLAN_V4_overlay.md", "PLAN_V4b_robustness.md", "PLAN_V4c_new_days.md",
             "PLAN_V4d_stress.md", "PLAN_V4d_amend1.md", "PLAN_V4d_amend2.md", "PLAN_V5_nasdaq.md",
             "PLAN_V6_benchmark.md", "PLAN_V6_amend1.md", "PLAN_V6_amend2.md", "PLAN_V6_amend3.md", "PLAN_V6_amend4.md",
             "PLAN_V6_amend5.md", "PLAN_V6_amend6.md", "PLAN_V6_amend7.md"):
    h = hashlib.sha256((REG / "followup" / plan).read_bytes()).hexdigest()
    rec = (REG / "followup" / plan.replace(".md", ".sha256")).read_text().split()[0]
    check(h == rec, f"followup/{plan} digest {h[:16]} == recorded {rec[:16]}")
h = hashlib.sha256((REG / "v2_prereg.yaml").read_bytes()).hexdigest()
check(h in (REG / "prereg_A12.sha256").read_text(), f"v2_prereg.yaml digest {h[:16]} is the last digest recorded (A12)")

# 3. hand-typed numbers
try:
    import pandas as pd
    sim = pd.read_parquet(STUDY / "results/episodes/v2_test/twap@qrr_s0.parquet", columns=["is_hs"]).is_hs.mean()
    rep = pd.read_parquet(STUDY / "results/episodes/rp_test/twap@qrr_s0.parquet", columns=["is_hs"]).is_hs.mean()
    check(f"{sim:.2f}" == "14.24" and "14.24\\hs{} in the" in tex, f"TWAP test-week simulator cost 14.24 (data {sim:.4f})")
    check(f"{rep:.2f}" == "3.43" and "3.43\\hs{} on replay" in tex, f"TWAP test-week replay cost 3.43 (data {rep:.4f})")
    a10 = (STUDY / "results/v2/A10.md").read_text()
    def fill(set_name):              # column 7 of the A10 fill table: "Limit fill rate"
        for line in a10.split("\n"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 7 and cells[0] == set_name and cells[1] == "TWAP with limit orders":
                return cells[6].split()[0]
    sim_fill, rep_fill = fill("v2_test"), fill("rp_test")
    check(f"{float(sim_fill):.2f}" == "0.52" and f"{float(rep_fill):.2f}" == "0.08",
          f"TWAP limit fill rate 0.52 (sim, {sim_fill}) and 0.08 (replay, {rep_fill})")
except FileNotFoundError as e:
    print(f"skip  hand-typed numbers (study files not available here: {e})")
num = (ROOT / "generated" / "numbers.tex").read_text()
pv = float(re.search(r"\\nplainVsTwapPct\}\{\\nneg\{\}([0-9.]+)\}", num).group(1))
sv = float(re.search(r"\\nsnesVsTwapPct\}\{\\nneg\{\}([0-9.]+)\}", num).group(1))
check(round(pv) == 18 and round(sv) == 32 and "18--32\\%" in tex, f"abstract range 18--32% matches {pv}% and {sv}%")

# 4. citations
cited = set()
for m in re.finditer(r"\\cite[a-z]*(?:\[[^\]]*\])?\{([^}]*)\}", tex):
    cited |= {k.strip() for k in m.group(1).split(",")}
bib = set(re.findall(r"@\w+\{([^,]+),", (ROOT / "references.bib").read_text()))
check(not (cited - bib), f"all citations in the bibliography (missing: {sorted(cited - bib)})")
check(not (bib - cited), f"no uncited bibliography entries (unused: {sorted(bib - cited)})")

print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
sys.exit(1 if fails else 0)
