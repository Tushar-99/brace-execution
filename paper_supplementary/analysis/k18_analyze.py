"""K18: the registered A13/A14/A15 fresh-day analyses (analyze.py e5; analyze_a14.py f1, f3, f15) on the re-run at the
registered kappa = k_ref = 18.58 (out_k18/), unchanged code: only a13stats.OUT points to out_k18.
  python k18_analyze.py e5|f1|f3|f15   -> out_k18/<E5|F1|F3|F15>_results.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import a13stats as S  # noqa: E402

S.OUT = S.A13 / "out_k18"
import analyze  # noqa: E402
import analyze_a14  # noqa: E402

if __name__ == "__main__":
    w = sys.argv[1]
    (analyze.e5 if w == "e5" else getattr(analyze_a14, w))()
