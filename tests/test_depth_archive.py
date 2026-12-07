import numpy as np
import pytest
from brace.v3.depth import npz_memmap


def test_stored_numeric_members(tmp_path):
    path = tmp_path / "tape.npz"
    a = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(6, 4))
    np.savez(path, depth=a, empty=a[:0])
    restored = npz_memmap(path, "depth")
    np.testing.assert_array_equal(restored, a)
    assert restored.flags.f_contiguous and not restored.flags.writeable
    assert npz_memmap(path, "empty").shape == (0, 4)
    writable = npz_memmap(path, "depth", copy_on_write=True)
    writable[0, 0] = 100
    assert npz_memmap(path, "depth")[0, 0] == a[0, 0]


def test_non_mappable_members(tmp_path):
    path = tmp_path / "tape.npz"
    np.savez(path, depth=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        npz_memmap(path, "depth")
    np.savez_compressed(path, depth=np.zeros((3, 2)))
    with pytest.raises(ValueError):
        npz_memmap(path, "depth")
