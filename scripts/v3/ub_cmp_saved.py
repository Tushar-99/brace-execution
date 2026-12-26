"""PLAN_V6 amendment 4: compare the deep windows that ub_rebuild_cmp.py rebuilt and saved (roots/<KEY>_deep_rb_<ASSET>/
deepwin_<draw>_<ASSET>_4096.npz) with the files the runs used, bitwise, and the buy mirrors. Used when the rebuild job saved
its windows but could not write its comparison record (the shared file system dropped).

  python ub_cmp_saved.py KEY ASSET   -> roots/<KEY>_deep_rb_<ASSET>/compare_<ASSET>.json
"""
import json
import sys

import numpy as np

from ub_build import B
from ub_rebuild_cmp import profile
from ub_registry import V3


def main(key, asset):
    sys.path.insert(0, "/wd/users/s24124/BRACE_v2/review_A13/scripts")
    from v4d_build import mirror_deep
    _, _, old, _, draws, _ = profile(key)
    new = V3 / f"roots/{key}_deep_rb_{asset}"
    res = {"venue": key, "asset": asset, "old": str(old), "new": str(new),
           "readback": json.loads((new / f"deep_{asset}_readback.json").read_text()), "draws": {},
           "note": "windows rebuilt from the read-back-checked book by 192586 (node-local); compared from the saved files"}
    res["readback"].pop("first_bad_rows", None)
    for dr in draws:
        with np.load(new / f"deepwin_{dr}_{asset}_{B}.npz") as z:
            nq, nq0 = z["qd"], z["q0d"]
        with np.load(old / f"deepwin_{dr}_{B}.npz") as z:
            oq, oq0 = z["qd"], z["q0d"]
        d = {"qd_equal": bool(np.array_equal(nq, oq)), "q0d_equal": bool(np.array_equal(nq0, oq0)),
             "qd_max_abs_diff": float(np.abs(nq - oq).max()), "q0d_max_abs_diff": float(np.abs(nq0 - oq0).max()),
             "qd_rows_differing": int((nq != oq).any(1).sum()), "q0d_rows_differing": int((nq0 != oq0).any(1).sum())}
        del oq, oq0
        mb = old / f"deepwin_{dr}_mbuy_{B}.npz"
        if mb.exists():
            with np.load(mb) as z:
                d["buy_qd_equal"] = bool(np.array_equal(mirror_deep(nq), z["qd"]))
                d["buy_q0d_equal"] = bool(np.array_equal(mirror_deep(nq0), z["q0d"]))
        else:
            d["buy_qd_equal"] = d["buy_q0d_equal"] = None
        d["identical"] = bool(d["qd_equal"] and d["q0d_equal"] and d["buy_qd_equal"] is not False
                              and d["buy_q0d_equal"] is not False)
        res["draws"][dr] = d
        print(dr, json.dumps(d), flush=True)
    res["all_identical"] = all(d["identical"] for d in res["draws"].values())
    (new / f"compare_{asset}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("venue", "asset", "all_identical")}), flush=True)
    sys.exit(0 if res["all_identical"] else 3)


if __name__ == "__main__":
    main(*sys.argv[1:3])
