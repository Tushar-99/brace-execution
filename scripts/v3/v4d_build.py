"""v4d (PLAN_V4d_stress.md): buy-side windows by mirroring the sell windows of a draw (gate G-mirror).

  python v4d_build.py DRAW     (rp_u25, rp_u25b, rp_u25c, rp_fresh, rp_fresh2, rp_fresh3, rp_fresh4)
-> <root>/results/replay_windows/<DRAW>_mbuy_4096.npz  (registered windows, x1_mirror.mirror, K = 3)
-> roots/<u25|fresh>_deep/deepwin_<DRAW>_mbuy_4096.npz (deep windows, bid and ask halves swapped)
-> roots/<u25|fresh>_deep/deepwin_<DRAW>_mbuy_4096.json (gate)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
from x1_mirror import mirror  # noqa: E402

V3 = Path("/wd/users/s24124/brace_v3")
KD, K, B = 10, 3, 4096
DEEP_IDX = [*range(K), *range(KD, KD + K)]        # deep bid 1..3, ask 1..3 = registered q0..q5


def paths(draw):
    v = "u25" if draw.startswith("rp_u25") else "nq" if draw.startswith("rp_nq") else "fresh"
    root = V3 / {"u25": "roots/u25_v3", "nq": "roots/nq_v5", "fresh": "roots/fresh_v3"}[v] / "results/replay_windows"
    deep = V3 / f"roots/{v}_deep"
    return root, deep


def mirror_deep(a):
    assert a.shape[1] == 2 * KD, a.shape
    return np.ascontiguousarray(np.concatenate([a[:, KD:], a[:, :KD]], 1))


def main(draw):
    root, deep = paths(draw)
    name = f"{draw}_mbuy"
    gate = {"draw": draw, "name": name}
    with np.load(root / f"{draw}_{B}.npz") as z:
        w = {k: z[k] for k in z.files}
    assert w["q"].shape[1] == 2 * K and w["j"].max() <= 4 * K + 1, "unexpected window layout"
    mw = mirror(w, K)
    back = mirror(mw, K)
    gate["involution_windows"] = all(np.array_equal(w[k], back[k]) for k in w)
    old = root / f"{draw}_buy_{B}.npz"                # an earlier mirrored file of the same draw (X1 / W2b), if any
    if old.exists():
        with np.load(old) as z:
            o = {k: z[k] for k in z.files}
        gate["existing_buy_file"] = old.name
        gate["existing_buy_file_equal"] = bool(set(o) == set(mw) and all(np.array_equal(o[k], mw[k]) for k in mw))
    dst = root / f"{name}_{B}.npz"
    if not dst.exists():
        tmp = root / f".{name}_{B}.{os.getpid()}.npz"
        np.savez(tmp, **mw)
        os.replace(tmp, dst)
    with np.load(dst) as z:                            # what the evaluation will read
        gate["written_windows_equal"] = all(np.array_equal(z[k], mw[k]) for k in mw)

    with np.load(deep / f"deepwin_{draw}_{B}.npz") as z:
        qd, q0d = z["qd"], z["q0d"]
    assert len(qd) == len(w["t"]), "deep windows do not match the registered windows"
    gate["sell_levels123_max_abs_diff"] = float(np.abs(qd[:, DEEP_IDX] - w["q"]).max())
    mqd, mq0d = mirror_deep(qd), mirror_deep(q0d)
    gate["involution_deep"] = bool(np.array_equal(mirror_deep(mqd), qd) and np.array_equal(mirror_deep(mq0d), q0d))
    gate["buy_levels123_max_abs_diff"] = float(np.abs(mqd[:, DEEP_IDX] - mw["q"]).max())
    del qd, q0d
    ddst = deep / f"deepwin_{name}_{B}.npz"
    if not ddst.exists():
        tmp = deep / f".deepwin_{name}_{B}.{os.getpid()}.npz"
        np.savez(tmp, qd=mqd, q0d=mq0d)                 # stored (not compressed): memory-mapped by eval_deep.build_env
        os.replace(tmp, ddst)
    gate["pass"] = bool(gate["involution_windows"] and gate["written_windows_equal"] and gate["involution_deep"]
                        and gate["buy_levels123_max_abs_diff"] <= 1e-6)
    (deep / f"deepwin_{name}_{B}.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate), flush=True)
    if not gate["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1])
