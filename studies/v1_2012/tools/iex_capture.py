"""Download one public DEEP+ capture into staging, pinned to a verified object generation."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import sys
import time
from pathlib import Path
from datetime import datetime


def fetch(day, stage):
    if len(day) != 8 or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day:
        raise ValueError("Invalid date")
    obj = f"data%2Ffeeds%2F{day}%2F{day}_IEXTP1_DPLS1.0.pcap.gz"
    meta_url = f"https://storage.googleapis.com/storage/v1/b/iex/o/{obj}?fields=size,md5Hash,generation"
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / f".download-{day}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--max-time", "45", meta_url]))
        size = int(meta["size"])
        digest = base64.b64decode(meta["md5Hash"], validate=True)
        gen = meta["generation"]
        if size <= 0 or len(digest) != 16 or not gen.isdigit():
            raise ValueError("Invalid object metadata")
        url = f"https://www.googleapis.com/download/storage/v1/b/iex/o/{obj}?alt=media&generation={gen}"
        final = stage / f"{day}.pcap.gz"
        part = stage / f".{day}.{gen}.partial"
        path = final if final.exists() else part
        if path == part and (not path.exists() or path.stat().st_size < size):
            subprocess.run(["curl", "-fsSL", "--connect-timeout", "30", "--max-time", "10800",
                            "--speed-limit", "1024", "--speed-time", "180", "--retry", "3",
                            "-C", "-", "-o", str(path), url], check=True)
        checksum = hashlib.md5()
        with path.open("rb") as capture:
            for chunk in iter(lambda: capture.read(8 * 1024 * 1024), b""):
                checksum.update(chunk)
        if path.stat().st_size != size or checksum.digest() != digest:
            with tempfile.NamedTemporaryFile(dir=stage, prefix=f".{day}.mismatch.", delete=False) as quarantine:
                os.replace(path, quarantine.name)
            if path == final:
                try:
                    (stage / f"{day}.verified.json").unlink()
                except FileNotFoundError:
                    pass
            raise ValueError(f"Capture size or MD5 mismatch for {day}")
        receipt = {"day": day, "bytes": size, "generation": gen, "md5_hex": checksum.hexdigest()}
        with tempfile.NamedTemporaryFile(mode="w", dir=stage, delete=False) as f:
            json.dump(receipt, f)
            f.write("\n")
        os.replace(f.name, stage / f"{day}.verified.json")
        if path != final:
            os.replace(path, final)
        return receipt


def stream_verified(day, stage, output, timeout=7200):
    """Read concurrently with a downloader and verify the complete stream before success."""
    if len(day) != 8 or not day.isdigit():
        raise ValueError("Invalid date")
    deadline = time.monotonic() + timeout
    final = stage / f"{day}.pcap.gz"
    receipt = stage / f"{day}.verified.json"
    while True:
        if final.exists() and receipt.exists():
            path = final
            break
        parts = list(stage.glob(f".{day}.*.partial"))
        if len(parts) == 1:
            path = parts[0]
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(day)
        time.sleep(1)
    try:
        capture = path.open("rb")
    except FileNotFoundError:  # downloader renamed the partial between list and open
        capture = final.open("rb")
    digest = hashlib.md5()
    count = 0
    with capture:
        while True:
            chunk = capture.read(2 * 1024 * 1024)
            if chunk:
                digest.update(chunk)
                output.write(chunk)
                count += len(chunk)
                continue
            if final.exists() and receipt.exists():
                record = json.loads(receipt.read_text())
                if count < record["bytes"] and count < os.fstat(capture.fileno()).st_size:
                    continue
                if count != record["bytes"] or record["md5_hex"] != digest.hexdigest() or record["day"] != day:
                    raise ValueError(f"Unverified capture stream for {day}")
                output.flush()
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(day)
            time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day")
    p.add_argument("stage", type=Path)
    p.add_argument("--stream-verified", action="store_true")
    a = p.parse_args()
    if a.stream_verified:
        stream_verified(a.day, a.stage, sys.stdout.buffer)
    else:
        print(json.dumps(fetch(a.day, a.stage)), flush=True)
