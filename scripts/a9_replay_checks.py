"""Command-line wrapper of brace.replay.checks (prereg amendment A9b checks).

  python -I scripts/a9_replay_checks.py [SET] [B] [ASSETS...]      (default rp_test, 64 episodes, all set assets)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brace.replay.checks import run_check  # noqa: E402
from brace.utils.common import load_config  # noqa: E402

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "rp_test"
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    print(json.dumps(run_check(load_config(), name, B, sys.argv[3:] or None), indent=1))
