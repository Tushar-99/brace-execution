"""G1 read-back (PLAN_V6 amendment 3): levels 1-3 of a SAVED deep-book file equal float32 of the registered queues.

  python ub_readback.py DEEP_NPZ EVENTS_PARQUET OUT_JSON [--split SPLIT]

The build gates G1 compared the deep rows in memory, before they were written through a disk-backed memmap and saved.
This reads the saved file back, row for row in file order, and compares bid/ask levels 1-3 of dq and dqp with the
registered q0..q5 and qp0..qp5 (as float32, the stored precision). With --split only rows of that split are compared
(CRYPTO: only test rows carry a deep book). Pass: every compared row equal (difference 0). Exit 2 on failure.
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/wd/users/s24124/brace_v3/code/src")
from brace.v3.depth import KD, K_REG, npz_memmap  # noqa: E402


def main(deep, events, out, split=None):
    qc = [f"q{i}" for i in range(2 * K_REG)] + [f"qp{i}" for i in range(2 * K_REG)]
    idx = [*range(K_REG), *range(KD, KD + K_REG)]
    dq, dqp = npz_memmap(deep, "dq"), npz_memmap(deep, "dqp")
    pf = pq.ParquetFile(events)
    n = pf.metadata.num_rows
    assert len(dq) == n and len(dqp) == n, (deep, len(dq), n)
    g = {"deep": str(deep), "events": str(events), "split": split, "rows": n, "rows_checked": 0,
         "max_abs_diff_f32": 0.0, "rows_bad": 0, "first_bad_rows": []}
    pos = 0
    for bt in pf.iter_batches(batch_size=4_000_000, columns=qc + (["split"] if split else [])):
        m = len(bt)
        r = np.stack([bt.column(c).to_numpy() for c in qc], 1).astype(np.float32)
        a, b = np.asarray(dq[pos:pos + m]), np.asarray(dqp[pos:pos + m])
        d = np.maximum(np.abs(a[:, idx] - r[:, :2 * K_REG]).max(1), np.abs(b[:, idx] - r[:, 2 * K_REG:]).max(1))
        if split:
            keep = bt.column("split").to_numpy(zero_copy_only=False).astype(str) == split
            d = np.where(keep, d, 0.0)
            g["rows_checked"] += int(keep.sum())
        else:
            g["rows_checked"] += m
        bad = np.flatnonzero(d > 0)
        g["rows_bad"] += len(bad)
        g["first_bad_rows"] += [int(pos + i) for i in bad[:10 - len(g["first_bad_rows"])]] if len(g["first_bad_rows"]) < 10 else []
        g["max_abs_diff_f32"] = max(g["max_abs_diff_f32"], float(d.max()) if m else 0.0)
        pos += m
    assert pos == n
    g["pass"] = bool(g["rows_checked"] > 0 and g["max_abs_diff_f32"] == 0.0)
    with open(out, "w") as fh:
        json.dump(g, fh, indent=1)
    print(json.dumps({k: g[k] for k in g if k != "first_bad_rows"}), flush=True)
    if not g["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    a = sys.argv[1:]
    sp = None
    if "--split" in a:
        i = a.index("--split")
        sp = a[i + 1]
        a = a[:i] + a[i + 2:]
    main(*a, split=sp)
