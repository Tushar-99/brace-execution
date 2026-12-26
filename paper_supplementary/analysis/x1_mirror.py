"""X1 (PLAN_X1.md): buy-side replay windows by mirroring recorded sell-side windows.

A buyer of Q in a book is a seller of Q in the price-mirrored book: bids <-> asks, price p -> -p (relative to the
window's first reference price), and every event's book side swapped (L_bid i <-> L_ask i, C_bid i <-> C_ask i,
M_bid <-> M_ask; unmapped events -1 stay). ReplaySim then runs unchanged; its seller's implementation shortfall on the
mirrored windows is the buyer's shortfall on the recorded windows (same arrival price, same fills, prices negated).
The mirror is an involution: mirror(mirror(w)) == w (checked below).

  python x1_mirror.py SRC.npz DST.npz [K]
"""
import os
import sys

import numpy as np


def side_map(K: int) -> np.ndarray:
    """Type index of the mirrored event (brace.data.lobster.type_index layout: L 0..2K-1, C 2K..4K-1, M 4K, 4K+1)."""
    m = np.arange(4 * K + 2)
    for i in range(K):
        m[i], m[K + i] = K + i, i                       # L_bid i <-> L_ask i
        m[2 * K + i], m[3 * K + i] = 3 * K + i, 2 * K + i   # C_bid i <-> C_ask i
    m[4 * K], m[4 * K + 1] = 4 * K + 1, 4 * K           # M_bid <-> M_ask
    return m


def mirror(w: dict, K: int = 3) -> dict:
    m = side_map(K)
    j = w["j"]
    out = dict(w)
    out["j"] = np.where(j >= 0, m[np.clip(j, 0, 4 * K + 1)], j).astype(j.dtype)
    out["q"] = np.concatenate([w["q"][:, K:2 * K], w["q"][:, :K]], 1).astype(w["q"].dtype)
    out["q0"] = np.concatenate([w["q0"][:, K:2 * K], w["q0"][:, :K]], 1).astype(w["q0"].dtype)
    out["p"] = (-w["p"]).astype(w["p"].dtype) + np.float32(0.0)     # + 0.0: no negative zeros
    return out


def main(src, dst, K=3):
    z = np.load(src)
    w = {k: z[k] for k in z.files}
    assert w["j"].max() <= 4 * K + 1 and w["q"].shape[1] == 2 * K, "unexpected window layout"
    mw = mirror(w, K)
    back = mirror(mw, K)                                 # involution check
    for k in w:
        assert np.array_equal(w[k], back[k]), f"mirror is not an involution on {k}"
    # sanity: the side-swap preserves event counts per type pair
    c0 = np.bincount(w["j"][w["j"] >= 0], minlength=4 * K + 2)
    c1 = np.bincount(mw["j"][mw["j"] >= 0], minlength=4 * K + 2)
    assert np.array_equal(c0[side_map(K)], c1)
    tmp = dst + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, **mw)
    os.replace(tmp, dst)
    print(f"{src} -> {dst}: {len(w['t'])} events, {len(w['start'])} episodes; involution ok", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
