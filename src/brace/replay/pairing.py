"""Checks for paired episodes evaluated on different CPU instruction sets."""
import numpy as np


def same_draws(frame, reference):
    """Match stock, horizon, and log-uniform size in row order.

    PyTorch's float32 exp may round to an adjacent float on different CPUs.
    Allow precisely the immediate neighbours of each positive reference size.
    """
    if (len(frame) != len(reference)
            or not frame.asset.equals(reference.asset)
            or not frame["T"].equals(reference["T"])):
        return False
    q = frame.q_frac.to_numpy()
    ref = reference.q_frac.to_numpy()
    if q.dtype != np.float32 or ref.dtype != np.float32 or not np.isfinite(ref).all() or not (ref > 0).all():
        return False
    return bool(((q >= np.nextafter(ref, np.float32(0)))
                 & (q <= np.nextafter(ref, np.float32(np.inf)))).all())
