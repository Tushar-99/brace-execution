"""UrgencyBench: diagnostic for gate G-mirror on CRYPTO (registered window q vs deep levels 1-3; absolute and relative)."""
import sys, json, numpy as np
sys.path.insert(0, "/wd/users/s24124/brace_v3/code/src")
from brace.v3.depth import npz_memmap, KD, K_REG
draw = sys.argv[1]
W = f"/wd/users/s24124/brace_v3/roots/crypto_v6/results/replay_windows/{draw}_4096.npz"
D = f"/wd/users/s24124/brace_v3/roots/crypto_deep/deepwin_{draw}_4096.npz"
q = np.asarray(npz_memmap(W, "q")); qd = npz_memmap(D, "qd")
idx = [*range(K_REG), *range(KD, KD + K_REG)]
st = np.asarray(npz_memmap(W, "start")); en = np.asarray(npz_memmap(W, "end"))
spec = json.load(open(f"/wd/users/s24124/brace_v3/tasks/v6_{draw}_spec.json")); A = len(spec["assets"])
out = {}
CH = 20_000_000
amax = rmax = 0.0; nbad = 0; worst = None
for s in range(0, len(q), CH):
    a = q[s:s+CH].astype(np.float64); b = np.asarray(qd[s:s+CH][:, idx], np.float64)
    d = np.abs(a - b); r = d / np.maximum(np.abs(a), 1e-12)
    nbad += int((d > 1e-6).sum())
    if d.max() > amax:
        i = np.unravel_index(d.argmax(), d.shape); amax = float(d.max()); worst = (s + int(i[0]), int(i[1]), float(a[i]), float(b[i]))
    rmax = max(rmax, float(r[d > 0].max()) if (d > 0).any() else 0.0)
# per asset
per = {}
for bb in range(len(st)):
    tk = spec["assets"][bb % A]
    a = q[st[bb]:en[bb]].astype(np.float64); b = np.asarray(qd[st[bb]:en[bb]][:, idx], np.float64)
    if len(a):
        d = np.abs(a - b); p = per.setdefault(tk, [0.0, 0.0, 0.0])
        p[0] = max(p[0], float(d.max())); p[1] = max(p[1], float((d / np.maximum(np.abs(a), 1e-12)).max())); p[2] = max(p[2], float(np.abs(a).max()))
print(json.dumps({"draw": draw, "rows": len(q), "max_abs": amax, "max_rel": rmax, "n_entries_gt_1e-6": nbad,
                  "worst(row,col,reg,deep)": worst, "per_asset(max_abs,max_rel,max_q)": per}, indent=1))
