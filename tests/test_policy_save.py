from pathlib import Path

import pytest
import torch

from brace.exp.common import save_policy


def test_interrupted_policy_save_preserves_previous_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "model.pt"
    link = tmp_path / "linked.pt"
    save_policy(target, "schedule", {"kind": "twap"})
    link.symlink_to(target)
    original = target.read_bytes()

    def fail_mid_write(obj, path):
        Path(path).write_bytes(b"partial")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", fail_mid_write)
    with pytest.raises(OSError):
        save_policy(link, "neural", {})
    assert link.is_symlink()
    assert target.read_bytes() == original
