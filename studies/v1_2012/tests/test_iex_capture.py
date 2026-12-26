import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("iex_capture", Path(__file__).resolve().parents[1] / "tools/iex_capture.py")
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def test_verified_fetch_reuses_resumable_partial_and_checks_the_stream(tmp_path, monkeypatch):
    data = b"recorded capture"
    day = "20261117"
    partial = tmp_path / f".{day}.123.partial"
    partial.write_bytes(data[:3])
    metadata = {"generation": "123", "size": str(len(data)), "md5Hash": base64.b64encode(hashlib.md5(data).digest()).decode()}
    monkeypatch.setattr(capture.subprocess, "check_output", lambda args: json.dumps(metadata).encode())
    def get(cmd, check):
        assert "generation=123" in cmd[-1] and "-C" in cmd and partial.read_bytes() == data[:3]
        with partial.open("ab") as out:
            out.write(data[3:])
    monkeypatch.setattr(capture.subprocess, "run", get)
    receipt = capture.fetch(day, tmp_path)
    assert receipt["bytes"] == len(data) and not partial.exists()
    output = io.BytesIO()
    capture.stream_verified(day, tmp_path, output)
    assert output.getvalue() == data
    (tmp_path / f"{day}.pcap.gz").write_bytes(data[::-1])
    with pytest.raises(ValueError, match="Unverified"):
        capture.stream_verified(day, tmp_path, io.BytesIO())


@pytest.mark.parametrize("name", [".20261117.123.partial", "20261117.pcap.gz"])
def test_bad_checksum_quarantines_file_and_allows_retry(tmp_path, monkeypatch, name):
    candidate = tmp_path / name
    candidate.write_bytes(b"bad")
    if name.endswith(".gz"):
        (tmp_path / "20261117.verified.json").write_text("{}")
    metadata = {"generation": "123", "size": "3", "md5Hash": base64.b64encode(hashlib.md5(b"yes").digest()).decode()}
    monkeypatch.setattr(capture.subprocess, "check_output", lambda _: json.dumps(metadata).encode())
    with pytest.raises(ValueError, match="mismatch"):
        capture.fetch("20261117", tmp_path)
    assert not (tmp_path / "20261117.verified.json").exists()
    assert not candidate.exists()
    assert list(tmp_path.glob(".20261117.mismatch.*"))[0].read_bytes() == b"bad"
