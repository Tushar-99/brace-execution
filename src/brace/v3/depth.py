"""BRACE v3 W1 / W4: the replay on the real 10-level book, with optional persistent impact (PLAN_V3.md).

W1a  build_deep: for every row of a market's registered events (same rows, same order), the book binned into KD = 10
     coarse levels a side from the raw 10-level books, by brace.data.itch.day_events with K = KD and the day's
     registered coarse tick w and hysteresis; raw shares. Gate G1: deep bins 1..3 equal the registered queues exactly.
     deep_windows: the rows of the registered replay windows of a set (same episodes), in the day's AES units.
W1b  DeepReplaySim: the A13 impact replay (harness.ImpactReplaySim) whose levels K+1..KD are the recorded deep bid
     queues at that moment; beyond KD the window's mean visible level size (the A14 rule) and a count of such orders.
W4   half_life h: the policy's executed volume refills with half-life h seconds (0 = the registered replay).
"""
from __future__ import annotations

import math

import numpy as np
import torch

KD = 10
K_REG = 3


def _eta(w: int, dcfg: dict) -> float:
    # brace.data.itch.process_asset pass 1: w = 1 exactly for large-tick days (median spread <= 1.5 ticks)
    return 0.5 if w == 1 else max(0.5, dcfg["hysteresis_frac"] * w)


def build_deep(ticker: str, reg_parquet, cfg: dict) -> dict:
    """Deep books of every registered event row of one asset. Returns arrays in the registered parquet's row order."""
    import pyarrow.parquet as pq
    from brace.data.itch import day_events, read_day
    dcfg = cfg["data"]
    ddeep = dict(dcfg, K=KD)
    qc = [f"q{i}" for i in range(2 * K_REG)] + [f"qp{i}" for i in range(2 * K_REG)]
    reg = pq.read_table(reg_parquet, columns=["t", "day", "w_d"] + qc).to_pandas()
    n = len(reg)
    dq = np.zeros((n, 2 * KD), np.float32)
    dqp = np.zeros((n, 2 * KD), np.float32)
    done = np.zeros(n, bool)
    gate = {"rows": n, "days": 0, "max_abs_diff_shares": 0.0, "t_offset_spread": 0.0}
    deep_idx = [*range(K_REG), *range(KD, KD + K_REG)]           # deep bid 1..3, ask 1..3
    regq = reg[qc].values
    for i, d in enumerate(dcfg["days"]):
        rows = np.flatnonzero(reg["day"].values == i)
        if not len(rows):
            continue
        m, ob = read_day(ticker, d["date"], dcfg)
        w = int(reg["w_d"].values[rows[0]])
        ev, _, _ = day_events(m, ob, ddeep, w, _eta(w, dcfg), d)
        assert len(ev) == len(rows), (ticker, d["date"], len(ev), len(rows))
        off = reg["t"].values[rows] - ev["t"].values
        gate["t_offset_spread"] = max(gate["t_offset_spread"], float(off.max() - off.min()))
        a = ev[[f"q{j}" for j in range(2 * KD)]].values
        b = ev[[f"qp{j}" for j in range(2 * KD)]].values
        r = regq[rows]
        diff = max(float(np.abs(a[:, deep_idx] - r[:, :2 * K_REG]).max()),
                   float(np.abs(b[:, deep_idx] - r[:, 2 * K_REG:]).max()))
        gate["max_abs_diff_shares"] = max(gate["max_abs_diff_shares"], diff)
        dq[rows], dqp[rows] = a, b
        done[rows] = True
        gate["days"] += 1
    gate["rows_done"] = int(done.sum())
    gate["pass"] = bool(done.all() and gate["max_abs_diff_shares"] == 0.0 and gate["t_offset_spread"] < 1e-6)
    return {"dq": dq, "dqp": dqp, "gate": gate}


def deep_windows(spec: dict, win: dict, events_dir, deep_dir, B: int, burn_in: float, only=None) -> dict:
    """Deep books for the registered windows `win` of a set (episode b <-> asset b % A, rows as episode_windows).
    `only` (a set of tickers) restricts the work to those assets (equivalence tests); None = all."""
    import pyarrow.parquet as pq
    A = len(spec["assets"])
    lens = win["end"] - win["start"]
    qd = np.zeros((int(lens.sum()), 2 * KD), np.float32)
    q0d = np.zeros((B, 2 * KD), np.float32)
    gate = {"max_abs_diff_q": 0.0, "max_abs_diff_t": 0.0}
    for ai, tk in enumerate(spec["assets"]):
        bs = [b for b in range(B) if b % A == ai]
        if not bs or (only is not None and tk not in only):
            continue
        tb = pq.read_table(f"{events_dir}/events_{tk}.parquet", columns=["t", "aes_d", "split"]
                           + [f"qp{i}" for i in range(2 * K_REG)]).to_pandas()
        z = np.load(f"{deep_dir}/deep_{tk}.npz")
        keep = np.flatnonzero(tb["split"].values == spec["split"])
        t, aes = tb["t"].values[keep], tb["aes_d"].values[keep].astype(np.float64)
        dq, dqp = z["dq"][keep], z["dqp"][keep]
        qreg = tb[[f"qp{i}" for i in range(2 * K_REG)]].values[keep]
        o = np.argsort(t, kind="stable")                         # brace.replay.replay._read_asset
        t, aes, dq, dqp, qreg = t[o], aes[o], dq[o], dqp[o], qreg[o]
        for b in bs:
            start, n = win["meta"][b, 1], int(win["meta"][b, 2])
            w0 = start - burn_in
            i0 = int(np.searchsorted(t, w0))
            s0, s1 = int(win["start"][b]), int(win["end"][b])
            assert s1 - s0 == n
            sl = slice(i0, i0 + n)
            gate["max_abs_diff_t"] = max(gate["max_abs_diff_t"], float(np.abs((t[sl] - w0).astype(np.float32)
                                                                                - win["t"][s0:s1]).max()) if n else 0.0)
            gate["max_abs_diff_q"] = max(gate["max_abs_diff_q"], float(np.abs((qreg[sl] / aes[sl, None]).astype(
                np.float32) - win["q"][s0:s1]).max()) if n else 0.0)
            qd[s0:s1] = dqp[sl] / aes[sl, None]
            q0d[b] = dq[i0] / aes[i0]
    gate["pass"] = bool(gate["max_abs_diff_q"] <= 1e-6 and gate["max_abs_diff_t"] <= 1e-3)
    return {"qd": qd, "q0d": q0d, "gate": gate}



def npz_memmap(path, name, *, copy_on_write=False):
    """Memory-map member `name` of an uncompressed .npz (np.savez) without reading it."""
    import struct
    import zipfile
    with open(path, "rb") as fh, zipfile.ZipFile(fh) as archive:
        info = archive.getinfo(name + ".npy")
        if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
            raise ValueError(f"{path}:{name} must be an unencrypted, stored NPY member")
        fh.seek(info.header_offset)
        header = fh.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}:{name} has an invalid ZIP local header")
        nlen, xlen = struct.unpack("<HH", header[26:30])
        start = info.header_offset + 30 + nlen + xlen
        fh.seek(start)
        version = np.lib.format.read_magic(fh)
        readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f"{path}:{name} uses unsupported NPY version {version}")
        shape, fortran, dtype = readers[version](fh)
        offset = fh.tell()
        if dtype.hasobject or any(n < 0 for n in shape):
            raise ValueError(f"{path}:{name} requires a numeric array with nonnegative dimensions")
        size = math.prod(shape) * dtype.itemsize
        if offset + size != start + info.file_size or info.compress_size != info.file_size:
            raise ValueError(f"{path}:{name} extent disagrees with the ZIP member size")
        if not size:
            return np.empty(shape, dtype=dtype, order="F" if fortran else "C")
        # Map the same open file even if the archive is replaced on another node.
        return np.memmap(fh, dtype=dtype, mode="c" if copy_on_write else "r", offset=offset, shape=shape,
                         order="F" if fortran else "C")


def deep_windows_lowmem(spec: dict, win: dict, events_dir, deep_dir, B: int, burn_in: float, only=None) -> dict:
    """deep_windows with bounded memory: t and split are read in full (the windows need them), every other column is
    read alone and only the episodes' rows are kept; the deep arrays are memory-mapped from the uncompressed npz.
    Same rows, same arithmetic (dtypes as in deep_windows), so the same output (checked by test_deepwin_lowmem.py)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    A = len(spec["assets"])
    lens = win["end"] - win["start"]
    qd = np.zeros((int(lens.sum()), 2 * KD), np.float32)
    q0d = np.zeros((B, 2 * KD), np.float32)
    gate = {"max_abs_diff_q": 0.0, "max_abs_diff_t": 0.0}
    for ai, tk in enumerate(spec["assets"]):
        bs = [b for b in range(B) if b % A == ai]
        if not bs or (only is not None and tk not in only):
            continue
        f = f"{events_dir}/events_{tk}.parquet"
        col = lambda c: pq.read_table(f, columns=[c]).column(c)
        keep = np.flatnonzero(pc.equal(col("split"), spec["split"]).to_numpy())
        t = col("t").to_numpy()[keep]
        o = np.argsort(t, kind="stable")                         # brace.replay.replay._read_asset
        t, frow = t[o], keep[o]
        del keep, o
        eps = []
        for b in bs:
            start, n = win["meta"][b, 1], int(win["meta"][b, 2])
            w0 = start - burn_in
            i0 = int(np.searchsorted(t, w0))
            s0, s1 = int(win["start"][b]), int(win["end"][b])
            assert s1 - s0 == n
            sl = slice(i0, i0 + n)
            gate["max_abs_diff_t"] = max(gate["max_abs_diff_t"], float(np.abs((t[sl] - w0).astype(np.float32)
                                                                                - win["t"][s0:s1]).max()) if n else 0.0)
            eps.append((b, i0, n, s0, s1))
        rows = np.concatenate([frow[i0:i0 + n] for _, i0, n, _, _ in eps])
        first = np.array([frow[i0] for _, i0, _, _, _ in eps])
        del t, frow
        x = col("aes_d").to_numpy()
        aes, aes0 = x[rows].astype(np.float64), x[first].astype(np.float64)
        del x
        qreg = np.empty((len(rows), 2 * K_REG), np.float64)
        for i in range(2 * K_REG):
            x = col(f"qp{i}").to_numpy()
            assert x.dtype == np.float64
            qreg[:, i] = x[rows]
            del x
        dqp = np.asarray(npz_memmap(f"{deep_dir}/deep_{tk}.npz", "dqp")[rows])
        dq0 = np.asarray(npz_memmap(f"{deep_dir}/deep_{tk}.npz", "dq")[first])
        pos = 0
        for k, (b, i0, n, s0, s1) in enumerate(eps):
            sl = slice(pos, pos + n)
            gate["max_abs_diff_q"] = max(gate["max_abs_diff_q"], float(np.abs((qreg[sl] / aes[sl, None]).astype(
                np.float32) - win["q"][s0:s1]).max()) if n else 0.0)
            qd[s0:s1] = dqp[sl] / aes[sl, None]
            q0d[b] = dq0[k] / aes0[k]
            pos += n
        del rows, first, aes, aes0, qreg, dqp, dq0
        print(f"{tk}: {len(bs)} episodes", flush=True)
    gate["pass"] = bool(gate["max_abs_diff_q"] <= 1e-6 and gate["max_abs_diff_t"] <= 1e-3)
    return {"qd": qd, "q0d": q0d, "gate": gate}

def make_deep_sim_class(ImpactReplaySim):
    """DeepReplaySim on top of review_A13 harness.ImpactReplaySim (imported by the caller with its env set up)."""

    class DeepReplaySim(ImpactReplaySim):
        def __init__(self, *a, deep=None, registered_visible=False, beyond="a14", **kw):
            super().__init__(*a, **kw)
            if registered_visible and self.half_life != 0:
                raise ValueError("Registered visible fills require instantaneous refill (h=0)")
            if beyond not in ("a14", "flat", "thin", "thick"):
                raise ValueError(f"unknown rule beyond the record: {beyond}")
            self.registered_visible = registered_visible
            self.beyond = beyond          # v4d (PLAN_V4d_stress.md): how depth beyond the KD recorded levels is priced
            self.R_qd = torch.as_tensor(deep["qd"][:, K_REG:KD], dtype=torch.float32, device=self.dev)   # bid 4..KD
            self.R_q0d = torch.as_tensor(deep["q0d"][:, K_REG:KD], dtype=torch.float32, device=self.dev)
            self.n_beyond_real = 0
            self.ep_deep = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
            self.ep_beyond = torch.zeros(self.B, dtype=torch.bool, device=self.dev)

        def reset(self):
            super().reset()
            self.ep_deep = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
            self.ep_beyond = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
            return self

        def deep_now(self):
            if self.R_qd.shape[0] == 0:
                return self.R_q0d.clamp_min(0)
            ptr = self.mst["ptr"]
            prev = (ptr - 1).clamp(min=0, max=max(self.R_qd.shape[0] - 1, 0))
            return torch.where((ptr > self.R_start).unsqueeze(1), self.R_qd[prev], self.R_q0d).clamp_min(0)

        def outstanding_volume(self, size):
            """Previously consumed depth at this decision time, in AES units."""
            if self.half_life <= 0:
                return torch.zeros_like(size)
            if math.isinf(self.half_life):
                return self.D
            return self.D * torch.pow(torch.tensor(0.5, device=self.dev),
                                      (self.t - self.tD).clamp_min(0) / self.half_life)

        def beyond_sizes(self, B, E2):
            """Levels beyond the record. a14: the window's mean visible level size (registered rule); thin / thick: 0.5 x /
            2 x that size; flat: unlimited depth one coarse tick beyond level KD (the cheapest price beyond the record)."""
            if self.beyond == "a14":
                return self.lvl_size.unsqueeze(1).expand(B, E2)
            if self.beyond == "flat":                   # no levels: agent_market prices the overflow at level KD + 1
                return torch.zeros(B, E2, dtype=self.lvl_size.dtype, device=self.dev)
            return ((0.5 if self.beyond == "thin" else 2.0) * self.lvl_size).unsqueeze(1).expand(B, E2)

        @staticmethod
        def price_market(sizes, price, D, rem):
            cum = sizes.cumsum(1)
            prev = cum - sizes
            lo, hi = D.unsqueeze(1), (D + rem).unsqueeze(1)
            fill = (torch.minimum(cum, hi) - torch.maximum(prev, lo)).clamp_min(0)
            filled = fill.sum(1)
            over = (rem - filled).clamp_min(0)
            cash = (fill * price).sum(1) + over * price[:, -1]
            exe = filled + over
            return fill, cash, exe

        def agent_market(self, size, mask, max_walk=12):
            # harness.ImpactReplaySim.agent_market with levels K+1..KD taken from the record
            K, B = self.K, self.B
            rem = torch.where(mask, size, torch.zeros_like(size)).clamp_min(0)
            D = self.outstanding_volume(rem)
            vis = self.q[:, :K].clamp_min(0)
            if self.registered_visible:
                # G2 uses the registered book walk as its numerical reference.
                # Its per-level debit and cash additions round differently from
                # summing many cumulative-depth intervals before booking a fill.
                from brace.sim.core import LOBSim
                shallow = mask & (rem > 0) & (rem <= vis.sum(1))
                if bool(shallow.any()):
                    LOBSim.agent_market(self, size, shallow, max_walk=max_walk)
                    self.n_orders += int((shallow & (rem > 1e-9)).sum())
                    self.D = torch.where(shallow, rem, self.D)
                    self.tD = torch.where(shallow, self.t, self.tD)
                    mask = mask & ~shallow
                    if not bool(mask.any()):
                        return
                    rem = torch.where(mask, rem, torch.zeros_like(rem))
            deep = self.deep_now()
            E2 = self.E - (KD - K)
            sizes = torch.cat([vis, deep, self.beyond_sizes(B, E2)], 1)
            price = self.pref.unsqueeze(1) - (torch.arange(K + self.E, device=self.dev).float() + 0.5)
            if self.beyond == "flat":
                # every share beyond the record at one coarse tick beyond level KD: price_market prices the overflow at
                # the last column, so cut the ladder there (a huge level size instead loses the depth below it in float32)
                sizes, price = sizes[:, :KD + 1], price[:, :KD + 1]
            fill, cash, exe = self.price_market(sizes, price, D, rem)
            act_any = mask & (rem > 1e-9)
            beyond_vis = act_any & ((D + rem) > vis.sum(1) + 1e-9)
            beyond_real = act_any & ((D + rem) > vis.sum(1) + deep.sum(1) + 1e-9)
            self.n_orders += int(act_any.sum())
            self.n_deep += int(beyond_vis.sum())
            self.n_beyond_real += int(beyond_real.sum())
            self.ep_deep |= beyond_vis
            self.ep_beyond |= beyond_real
            self.fill_vol = self.fill_vol + exe
            self.fill_cash = self.fill_cash + cash
            self.ag_inv = self.ag_inv - exe
            for i in range(K):                                  # visible levels in book order, as LOBSim.agent_market
                c = fill[:, i]
                a = c > 0
                self.ep_trade_vol = self.ep_trade_vol + c
                self.ep_signed = self.ep_signed - c
                self.flow_ema = torch.where(a, 0.9 * self.flow_ema - 0.1 * c, self.flow_ema)
                self.tsl_trade = torch.where(a, torch.zeros_like(self.tsl_trade), self.tsl_trade)
            moved = exe > 0
            self.D = torch.where(moved, D + exe, self.D)
            self.tD = torch.where(moved, self.t, self.tD)

    return DeepReplaySim


def build_deep_lowmem(ticker: str, reg_parquet, cfg: dict, tmpdir) -> dict:
    """build_deep with bounded memory (2 Dec: INTC, 303 M rows, was killed at 117 GB): the registered rows are read one
    day at a time (pyarrow day filter; file order, as np.flatnonzero over the full day column) and dq / dqp are
    disk-backed memmaps. Same day_events call, same assignments, same gate G1."""
    import pyarrow.parquet as pq
    from pathlib import Path
    from brace.data.itch import day_events, read_day
    dcfg = cfg["data"]
    ddeep = dict(dcfg, K=KD)
    qc = [f"q{i}" for i in range(2 * K_REG)] + [f"qp{i}" for i in range(2 * K_REG)]
    day_all = pq.read_table(reg_parquet, columns=["day"]).column("day").to_numpy()
    n = len(day_all)
    tmpdir = Path(tmpdir)
    dq = np.lib.format.open_memmap(tmpdir / f".deep_{ticker}.dq.npy", mode="w+", dtype=np.float32, shape=(n, 2 * KD))
    dqp = np.lib.format.open_memmap(tmpdir / f".deep_{ticker}.dqp.npy", mode="w+", dtype=np.float32, shape=(n, 2 * KD))
    done = np.zeros(n, bool)
    gate = {"rows": n, "days": 0, "max_abs_diff_shares": 0.0, "t_offset_spread": 0.0, "builder": "lowmem"}
    deep_idx = [*range(K_REG), *range(KD, KD + K_REG)]
    for i, d in enumerate(dcfg["days"]):
        rows = np.flatnonzero(day_all == i)
        if not len(rows):
            continue
        tb = pq.read_table(reg_parquet, columns=["t", "w_d"] + qc, filters=[("day", "==", i)])
        assert tb.num_rows == len(rows), (ticker, i, tb.num_rows, len(rows))
        reg_t = tb.column("t").to_numpy()
        w = int(tb.column("w_d").to_numpy()[0])
        r = np.stack([tb.column(c).to_numpy() for c in qc], 1)
        del tb
        m, ob = read_day(ticker, d["date"], dcfg)
        ev, _, _ = day_events(m, ob, ddeep, w, _eta(w, dcfg), d)
        assert len(ev) == len(rows), (ticker, d["date"], len(ev), len(rows))
        off = reg_t - ev["t"].values
        gate["t_offset_spread"] = max(gate["t_offset_spread"], float(off.max() - off.min()))
        a = ev[[f"q{j}" for j in range(2 * KD)]].values
        b = ev[[f"qp{j}" for j in range(2 * KD)]].values
        diff = max(float(np.abs(a[:, deep_idx] - r[:, :2 * K_REG]).max()),
                   float(np.abs(b[:, deep_idx] - r[:, 2 * K_REG:]).max()))
        gate["max_abs_diff_shares"] = max(gate["max_abs_diff_shares"], diff)
        dq[rows], dqp[rows] = a, b
        done[rows] = True
        gate["days"] += 1
        del ev, m, ob, a, b, r
    dq.flush(); dqp.flush()
    gate["rows_done"] = int(done.sum())
    gate["pass"] = bool(done.all() and gate["max_abs_diff_shares"] == 0.0 and gate["t_offset_spread"] < 1e-6)
    return {"dq": dq, "dqp": dqp, "gate": gate}
