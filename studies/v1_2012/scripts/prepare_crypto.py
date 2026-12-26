"""Tardis crypto (Coinbase SOL-USD) -> QR events (evaluation-only simulator for E9)."""
import sys
sys.path.insert(0, "src")
from brace.utils.common import load_config
from brace.data.tardis import process_crypto
if __name__ == "__main__":
    process_crypto(load_config())
