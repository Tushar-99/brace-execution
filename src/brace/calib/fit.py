"""Calibration of every simulator family on the TRAINING split only (leakage rules, PDF 5B).

Outputs (data/processed/sim_params_<split>.pt):
  tables      AssetTables (QR intensities, invariant distributions, size pmfs, theta)
  residual    QR-R residual net state_dict (+ validation LL, epsilon from block bootstrap)
  generative  unconstrained GRU point process state_dict
  mdqr        MDQR-lite state_dict
  hawkes      QR-Hawkes (log_alpha, log_beta) per asset
  sdhawkes    state-dependent Hawkes params per asset
  knn         clusters and transitions per asset
  abm         agent-based market parameters per asset
  occupancy   low-likelihood state indicator tables per asset
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from brace.calib.qr_calib import calibrate_qr
from brace.calib.seqdata import asset_sequence, segment, fake_sim
from brace.data.lobster import load_events, SIZE_EDGES
from brace.sim.core import AssetTables, LOBSim, type_layout
from brace.sim.models import (QRModel, QRRModel, ResidualNet, MDQRNet, N_GROUPS, group_of,
                              qr_base_rates, side_has_liquidity_mask, SDHawkesModel)
from brace.utils.common import DATA_PROC, get_logger, set_seed

log = get_logger("calib.fit")


# ============================================================================= QR tables
# columns read by build_tables / calibrate_qr (v2: reading only these keeps a 45-million-row test period in memory)
TABLE_COLS = (["t", "split", "day", "tix", "kind", "sbin", "dpref", "pref_pre", "w_d", "aes_d"]
              + [f"n{i}" for i in range(6)] + [f"np{i}" for i in range(6)] + [f"q{i}" for i in range(6)])


def _aes_col(sub, meta):
    """v2: per-event AES of the event's own day (column aes_d); falls back to the asset AES for v1 event files."""
    return sub["aes_d"].values.astype(np.float64) if "aes_d" in sub else np.full(len(sub), meta.aes)


def split_constants(meta, split: str) -> dict:
    """v2: asset constants of a split (period) or of one day ('day_<date>'); v1 meta files: the training values."""
    base = {"tick_bps": meta.tick_bps, "aes": meta.aes, "daily_volume_units": meta.daily_volume / meta.aes,
            "sigma_d": meta.sigma_d, "large_tick": meta.large_tick, "w": meta.w}
    bs, bd = getattr(meta, "by_split", None), getattr(meta, "by_day", None)
    if not bs:
        return base
    if split.startswith("day_"):
        d = bd[split[4:]]
        sp = bs[d["split"]]
        return {**sp, "tick_bps": d["tick_bps"], "aes": d["aes"], "daily_volume_units": d["volume_units"],
                "sigma_d": d["sigma_d"], "w": d["w"], "large_tick": d["large_tick"]}
    key = "test" if split == "hivol" else split
    return bs[key] if key in bs else bs["train"]      # (not bs.get(key, bs["train"]): markets without a training split, A9a)


def build_tables(cfg: dict, split: str = "train", assets: list | None = None) -> tuple[AssetTables, dict]:
    K, nmx, smx = cfg["data"]["K"], cfg["data"]["n_max"], cfg["data"]["size_max"]
    assets = assets or cfg["data"]["assets"]
    lam, inv, invm, sz, th, tbps, aes, vd, sig, rate, lt, init, nmed = ([] for _ in range(13))
    extras = {}
    for tk in assets:
        ev, meta, _ = load_events(tk, split=split, columns=TABLE_COLS)   # v2: only this split's rows and columns
        cs = split_constants(meta, split)
        c = calibrate_qr(ev, K, nmx, smx, split=split)
        lam.append(c["lam"])
        inv.append(np.cumsum(c["inv"], -1))
        invm.append(np.cumsum(c["inv_after_move"]))
        sz.append(np.cumsum(c["size_pmf"], -1))
        th.append(c["theta_direct"])
        tbps.append(cs["tick_bps"])
        aes.append(cs["aes"])
        vd.append(cs["daily_volume_units"])
        sig.append(cs["sigma_d"])
        rate.append(c["event_rate"])
        lt.append(float(cs["large_tick"]))
        nmed.append(c["n_med"])
        sub = ev[ev["split"] == split]
        st = np.stack([sub[f"n{i}"].values for i in range(2 * K)], -1).clip(0, nmx)
        rs = np.random.default_rng(0).choice(len(st), size=min(20000, len(st)), replace=False)
        stf = np.stack([sub[f"q{i}"].values for i in range(2 * K)], -1) / _aes_col(sub, meta)[:, None]
        init.append(torch.as_tensor(stf[rs].clip(0, nmx), dtype=torch.float32))
        # v2 events: the variance is already in coarse ticks (qr_calib.realised_pref_var), so w = 1 here
        extras[tk] = {"rv_per_sec_ticks2": c["rv_per_sec"], "w": 1 if "w_d" in ev else cs["w"], "theta_direct": c["theta_direct"],
                      "mean_best": float((c["inv"][0] * np.arange(nmx + 1)).sum()), "event_rate": c["event_rate"],
                      "counts": c["counts"], "time_at": c["time_at"]}
    T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)
    tab = AssetTables(names=list(assets), lam_qr=T(lam), inv_cdf=T(inv), inv_move_cdf=T(invm), size_cdf=T(sz),
                      theta=T(th), theta_reinit=torch.zeros(len(assets)), tick_bps=T(tbps), aes=T(aes),
                      vd_units=T(vd), sigma_d=T(sig), event_rate=T(rate), large_tick=T(lt), init_states=init,
                      c_stab=torch.zeros(len(assets)), n_med=T(nmed), size_edges=T(SIZE_EDGES),
                      n_max=nmx, size_max=smx, K=K)
    return tab, extras


@torch.no_grad()
def simulate_stats(tab: AssetTables, model, a: int, B: int, T: float, seed: int, dev="cuda") -> dict:
    sub = tab.subset([a]).to(dev)
    sim = LOBSim(sub, model, B, torch.zeros(B, dtype=torch.long), device=dev, seed=seed).reset()
    grid = np.arange(0, T + 1e-9, 60.0)
    prefs, best, nev = [sim.pref.clone()], [], 0
    for g in grid[1:]:
        tt = torch.full((B,), g, device=dev)
        sim.run_until(tt, cap=200000)
        prefs.append(sim.pref.clone())
        best.append(torch.cat([sim.q[:, 0], sim.q[:, sub.K]]).mean().item())
    P = torch.stack(prefs, 1)
    rv = P.diff(dim=1).var().item() / 60.0
    return {"rv_w2": rv, "mean_best": float(np.mean(best)), "events_per_sec": float(sim.ep_events.mean() / T)}


def fit_theta(tab: AssetTables, extras: dict, cfg: dict, dev="cuda", rounds: int = 2, cache_name: str | None = None,
              fixed_from: dict | None = None) -> dict:
    """Coordinate search per asset over (c_stab, theta, theta_reinit) so that the QR simulator
    matches the empirical 60-s realised variance of p_ref and the mean best-queue size.
    Results are cached in results/calibration/theta_fit_<cache_name>.json and reused."""
    import json
    from brace.utils.common import RESULTS
    cpath = RESULTS / "calibration" / f"theta_fit_{cache_name}.json" if cache_name else None
    if cpath is not None and cpath.exists():
        cached = json.load(open(cpath))
        if all(tk in cached for tk in tab.names):
            for a, tk in enumerate(tab.names):
                tab.c_stab[a], tab.theta[a], tab.theta_reinit[a] = (cached[tk]["c_stab"], cached[tk]["theta"],
                                                                    cached[tk]["theta_reinit"])
                cached[tk].setdefault("theta_direct", extras[tk]["theta_direct"])
                cached[tk].setdefault("target_event_rate", extras[tk]["event_rate"])
            log.info(f"theta fit loaded from {cpath}")
            return cached
    res = {}
    c_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for a, tk in enumerate(tab.names):
        target_rv = extras[tk]["rv_per_sec_ticks2"] / extras[tk]["w"] ** 2
        target_q = extras[tk]["mean_best"]

        def loss_of(s):
            # v2: guard against a zero realised-variance target (an asset without price moves on a day)
            return abs(math.log(max(s["rv_w2"], 1e-9) / max(target_rv, 1e-9))) + abs(math.log(max(s["mean_best"], 1e-3) / max(target_q, 1e-3)))

        cache = {}

        def ev(c, th, tr):
            key = (c, th, tr)
            if key not in cache:
                tab.c_stab[a], tab.theta[a], tab.theta_reinit[a] = c, th, tr
                cache[key] = simulate_stats(tab, QRModel(), a, B=512, T=240.0, seed=1, dev=dev)
            return loss_of(cache[key]), cache[key]

        c, th, tr = 0.0, float(round(extras[tk]["theta_direct"], 2)), 0.0
        if fixed_from is not None and tk in fixed_from:
            # evaluation-period simulators: keep c_stab and theta_reinit from the training fit, refit theta
            c, tr = fixed_from[tk]["c_stab"], fixed_from[tk]["theta_reinit"]
            th = min(cfg["sim"]["theta_grid"] + [fixed_from[tk]["theta"]], key=lambda x: ev(c, x, tr)[0])
            rounds = 0
        for _ in range(rounds):
            c = min(c_grid, key=lambda x: ev(x, th, tr)[0])
            th = min(cfg["sim"]["theta_grid"] + [float(round(extras[tk]["theta_direct"], 2))], key=lambda x: ev(c, x, tr)[0])
            tr = min(cfg["sim"]["theta_reinit_grid"], key=lambda x: ev(c, th, x)[0])
        L, s = ev(c, th, tr)
        tab.c_stab[a], tab.theta[a], tab.theta_reinit[a] = c, th, tr
        res[tk] = {"c_stab": c, "theta": th, "theta_reinit": tr, "loss": L, "sim": s,
                   "target_rv_w2": target_rv, "target_mean_best": target_q, "target_event_rate": extras[tk]["event_rate"],
                   "theta_direct": extras[tk]["theta_direct"], "n_evals": len(cache)}
        log.info(f"theta fit {tk}: c={c} theta={th} reinit={tr} loss={L:.3f} sim={s} targets rv={target_rv:.4f} q={target_q:.2f}")
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(cpath, "w"), indent=1, default=float)
    return res


# ============================================================================= sequence likelihoods
def _rates_qr(tab, q, asset, K):
    return qr_base_rates(fake_sim(tab, q, asset, K), q)


def rnn_loglik(net, batch, tab, K, b, kind="qrr", chunk=256, h0=None, train=False, Phi=None, return_terms=False,
               mask_trades=False):
    """Per-event log-likelihood [S, L] for QR-R ('qrr') or unconstrained generative ('gen')."""
    S, L = batch["j"].shape
    dev = batch["j"].device
    h = torch.zeros(S, net.hidden, device=dev) if h0 is None else h0
    lls, slls, terms = [], [], []
    nT = 4 * K + 2
    for n in range(L):
        q = batch["qpre"][:, n]
        a = batch["asset"]
        g = net.g(h, q, a)
        if Phi is not None:
            fs = fake_sim(tab, q, a, K)
            psi = torch.cat([h, _bookf(q, K), torch.zeros(S, 2, device=dev), torch.ones(S, 1, device=dev)], -1)
            g = g + psi @ Phi
        if kind == "qrr":
            base = _rates_qr(tab, q, a, K)
            lam = base * torch.exp(b * torch.tanh(g))
        else:
            lam = F.softplus(g) * side_has_liquidity_mask(fake_sim(tab, q, a, K))
        j = batch["j"][:, n]
        dt = batch["dt"][:, n]
        ll = torch.log(lam.gather(1, j.unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - lam.sum(-1) * dt
        lls.append(ll)
        if return_terms:
            terms.append((g.detach(), h.detach()))
        if kind == "gen":
            sl = net.size_head(torch.cat([h, net.enc.state_input(q, a)], -1)).view(S, 3, 20)
            kd = torch.where(j < 2 * K, 0, torch.where(j < 4 * K, 1, 2))
            sl = sl[torch.arange(S, device=dev), kd]
            slls.append(-F.cross_entropy(sl, batch["vb"][:, n], reduction="none"))
        x = net.enc.event_input(j, batch["v"][:, n], dt, batch["qpost"][:, n], a)
        h_new = net.cell(x, h)
        h = torch.where((j >= 4 * K).unsqueeze(-1), h, h_new) if mask_trades else h_new
        if train and (n + 1) % chunk == 0:
            h = h.detach()
    out = torch.stack(lls, 1)
    if kind == "gen":
        return out, torch.stack(slls, 1), h
    return out, None, h


def _bookf(q, K):
    from brace.sim.models import book_features
    return book_features(q, K)


def fit_rnn(cfg, tab, seqs_tr, seqs_va, asset_ids, kind="qrr", b=1.0, epochs=None, seed=0, dev="cuda",
            log_every=1, verbose=True, mask_trades=False, init_state=None):
    rc = cfg["residual"]
    set_seed(seed)
    K = cfg["data"]["K"]
    nT = 4 * K + 2
    net = ResidualNet(nT, K, len(tab.names), hidden=rc["hidden"], unconstrained=(kind == "gen")).to(dev)
    if kind == "gen":   # unconstrained model: start from a sensible scale (softplus^-1 of mean rate)
        with torch.no_grad():
            net.head[-1].bias.fill_(-1.0)
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.Adam(net.parameters(), lr=rc["lr"])
    seg_len = rc["chunk"] * 8
    tr = segment(seqs_tr, asset_ids, seg_len, dev)
    va = segment(seqs_va, asset_ids, seg_len, dev)
    best = (-1e18, None)
    hist = []
    epochs = epochs or rc["epochs"]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(tr["j"].shape[0], device=dev)
        for i in range(0, len(perm), rc["batch"]):
            idx = perm[i:i + rc["batch"]]
            bt = {k: v[idx] for k, v in tr.items()}
            # truncated BPTT over chunks
            h = None
            for c0 in range(0, seg_len, rc["chunk"]):
                sb = {k: (v[:, c0:c0 + rc["chunk"]] if v.dim() > 1 else v) for k, v in bt.items()}
                ll, sll, h = rnn_loglik(net, sb, tab, K, b, kind=kind, h0=h, train=True, mask_trades=mask_trades)
                loss = -ll.mean() - (sll.mean() if sll is not None else 0.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                h = h.detach()
        vll = eval_rnn(net, va, tab, K, b, kind, mask_trades=mask_trades)
        hist.append(vll)
        if verbose:
            log.info(f"[{kind}] epoch {ep} val ll/event {vll:.4f}")
        if vll > best[0]:
            best = (vll, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    return net, best[0], hist


@torch.no_grad()
def eval_rnn(net, data, tab, K, b, kind, per_asset=False, mask_trades=False, return_all=False):
    net.eval()
    ll, _, _ = rnn_loglik(net, data, tab, K, b, kind=kind, mask_trades=mask_trades)
    if return_all:
        return ll
    if per_asset:
        return {int(a): float(ll[data["asset"] == a].mean()) for a in data["asset"].unique()}
    return float(ll.mean())


@torch.no_grad()
def qr_loglik(tab, seq: dict, a: int, K: int, dev="cuda") -> np.ndarray:
    q = torch.as_tensor(seq["qpre"], device=dev)
    asset = torch.full((len(q),), a, device=dev, dtype=torch.long)
    lam = _rates_qr(tab, q, asset, K)
    j = torch.as_tensor(seq["j"], device=dev)
    dt = torch.as_tensor(seq["dt"], device=dev)
    ll = torch.log(lam.gather(1, j.unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - lam.sum(-1) * dt
    return ll.cpu().numpy()


# ============================================================================= MDQR-lite
def fit_mdqr(cfg, tab, seqs_tr, seqs_va, asset_ids, epochs=8, seed=0, dev="cuda"):
    set_seed(seed)
    K = cfg["data"]["K"]
    nT = 4 * K + 2
    net = MDQRNet(nT, K, len(tab.names)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)

    def cat(seqs):
        q = np.concatenate([s["qpre"] for s in seqs])
        j = np.concatenate([s["j"] for s in seqs])
        last = np.concatenate([np.r_[-1, s["j"][:-1]] for s in seqs])
        v = np.concatenate([s["vb"] for s in seqs])
        dt = np.concatenate([s["dt"] for s in seqs])
        a = np.concatenate([np.full(s["n"], aid) for s, aid in zip(seqs, asset_ids)])
        T = lambda x, dt_=None: torch.as_tensor(x, device=dev)
        return T(q), T(j), T(last), T(v), T(dt), T(a)

    tr, va = cat(seqs_tr), cat(seqs_va)

    def ll_of(d, idx=None):
        q, j, last, v, dt, a = (x if idx is None else x[idx] for x in d)
        r, s = net(q, last, a)
        lam = F.softplus(r) * side_has_liquidity_mask(fake_sim(tab, q, a, K))
        ll = torch.log(lam.gather(1, j.unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - lam.sum(-1) * dt
        kd = torch.where(j < 2 * K, 0, torch.where(j < 4 * K, 1, 2))
        sl = s.view(-1, 3, 20)[torch.arange(len(j), device=dev), kd]
        sll = -F.cross_entropy(sl, v, reduction="none")
        return ll, sll

    best = (-1e18, None)
    n = len(tr[0])
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 8192):
            ll, sll = ll_of(tr, perm[i:i + 8192])
            loss = -(ll.mean() + sll.mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            vll = float(ll_of(va)[0].mean())
        log.info(f"[mdqr] epoch {ep} val ll/event {vll:.4f}")
        if vll > best[0]:
            best = (vll, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    return net, best[0]


@torch.no_grad()
def mdqr_loglik(net, tab, seq, a, K, dev="cuda"):
    q = torch.as_tensor(seq["qpre"], device=dev)
    j = torch.as_tensor(seq["j"], device=dev)
    last = torch.as_tensor(np.r_[-1, seq["j"][:-1]], device=dev)
    dt = torch.as_tensor(seq["dt"], device=dev)
    asset = torch.full((len(q),), a, device=dev, dtype=torch.long)
    r, _ = net(q, last, asset)
    lam = F.softplus(r) * side_has_liquidity_mask(fake_sim(tab, q, asset, K))
    return (torch.log(lam.gather(1, j.unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - lam.sum(-1) * dt).cpu().numpy()


# ============================================================================= Hawkes (chunked exact likelihood)
def _excitation(src: torch.Tensor, dt: torch.Tensor, beta: torch.Tensor, C: int = 256):
    """H_after[n] = H_after[n-1] e^{-beta dt_n} + src[n]  (src one-hot [N, G]).

    Fully vectorised: within-chunk lower-triangular decay matrices + chunk-level carry matrix.
    Returns H_after [N, G]."""
    N, G = src.shape
    nC = (N + C - 1) // C
    pad = nC * C - N
    src_p = F.pad(src, (0, 0, 0, pad))
    dt_p = F.pad(dt, (0, pad))
    t = torch.cumsum(dt_p, 0).view(nC, C)                        # absolute times
    t_prev_end = torch.cat([t.new_zeros(1), t[:-1, -1]])          # time of last event of prev chunk
    tau = t - t_prev_end.unsqueeze(1)                              # [nC, C]
    S = src_p.view(nC, C, G)
    diff = tau.unsqueeze(2) - tau.unsqueeze(1)                     # [nC, C, C] tau_n - tau_m
    mask = torch.tril(torch.ones(C, C, device=src.device, dtype=torch.bool))
    D = torch.where(mask, torch.exp(-beta * diff.clamp_min(0)), torch.zeros_like(diff))
    local = D @ S                                                 # [nC, C, G] contributions within chunk
    local_end = local[:, -1]                                       # [nC, G]
    Tend = t[:, -1]
    dT = Tend.unsqueeze(1) - Tend.unsqueeze(0)                     # [nC, nC]
    Mc = torch.where(torch.tril(torch.ones(nC, nC, device=src.device, dtype=torch.bool)),
                     torch.exp(-beta * dT.clamp_min(0)), torch.zeros_like(dT))
    H_end = Mc @ local_end                                         # [nC, G]
    H_start = torch.cat([H_end.new_zeros(1, G), H_end[:-1]])       # carried into chunk c
    H_after = local + torch.exp(-beta * tau).unsqueeze(-1) * H_start.unsqueeze(1)
    return H_after.reshape(nC * C, G)[:N]


def hawkes_terms(seq, tab, a, K, dev):
    q = torch.as_tensor(seq["qpre"], device=dev)
    asset = torch.full((len(q),), a, device=dev, dtype=torch.long)
    fs = fake_sim(tab, q, asset, K)
    return {"base": _rates_qr(tab, q, asset, K), "mask": side_has_liquidity_mask(fs),
            "j": torch.as_tensor(seq["j"], device=dev), "dt": torch.as_tensor(seq["dt"], device=dev),
            "q": q}


def hawkes_ll(params, T, src, K, sd=False):
    """Per-event log-likelihood for QR-Hawkes (sd=False) or state-dependent Hawkes (sd=True)."""
    beta = torch.exp(params["log_beta"])
    dt = T["dt"]
    Ha = _excitation(src, dt, beta)                                # after each event
    Hprev = torch.cat([Ha.new_zeros(1, Ha.shape[1]), Ha[:-1]])     # after previous event
    Hpre = Hprev * torch.exp(-beta * dt).unsqueeze(-1)             # just before event n
    alpha = torch.exp(params["log_alpha"]).reshape(Ha.shape[1], -1)  # [G, nT]
    exc_pre = (Hpre @ alpha) * T["mask"]
    comp_exc = ((Hprev @ alpha) * T["mask"]).sum(-1) * (1 - torch.exp(-beta * dt)) / beta
    if sd:
        mu = torch.exp(params["log_mu"])                           # [3, 4, nT]
        s = SDHawkesModel.imb_bucket(T["q"], K)
        nb = SDHawkesModel.qbucket(T["q"][:, T["qidx"]])
        base = torch.gather(mu[s], 1, nb.unsqueeze(1)).squeeze(1) * T["mask"]
    else:
        base = T["base"]
    lam = base + exc_pre
    j = T["j"]
    return torch.log(lam.gather(1, j.unsqueeze(1)).squeeze(1).clamp_min(1e-8)) - base.sum(-1) * dt - comp_exc


def fit_hawkes(seq_tr, seq_va, tab, a, K, sd=False, iters=200, dev="cuda", max_events=150000):
    nT = 4 * K + 2
    grp = group_of(K).to(dev)
    Ttr = hawkes_terms({k: (v[:max_events] if isinstance(v, np.ndarray) else v) for k, v in seq_tr.items()}, tab, a, K, dev)
    # validation capped like training: a full 2025 trading day does not fit in GPU memory (unchanged for the 2012 data,
    # whose validation split is shorter than max_events)
    Tva = hawkes_terms({k: (v[:max_events] if isinstance(v, np.ndarray) else v) for k, v in seq_va.items()}, tab, a, K, dev)
    _, qidx, _, _ = type_layout(K)
    for T in (Ttr, Tva):
        T["qidx"] = qidx.to(dev)

    def src_of(T):
        if sd:
            s = SDHawkesModel.imb_bucket(T["q"], K)
            return F.one_hot(s * N_GROUPS + grp[T["j"]], 3 * N_GROUPS).float()
        return F.one_hot(grp[T["j"]], N_GROUPS).float()

    G = 3 * N_GROUPS if sd else N_GROUPS
    params = {"log_alpha": torch.full((G, nT), -4.0, device=dev, requires_grad=True),
              "log_beta": torch.tensor(math.log(2.0), device=dev, requires_grad=True)}
    if sd:
        rate = float(len(Ttr["j"]) / Ttr["dt"].sum().item()) / nT
        params["log_mu"] = torch.full((3, 4, nT), math.log(rate), device=dev, requires_grad=True)
    opt = torch.optim.Adam(params.values(), lr=0.05)
    s_tr, s_va = src_of(Ttr), src_of(Tva)
    best = (-1e18, None)
    for it in range(iters):
        ll = hawkes_ll(params, Ttr, s_tr, K, sd).mean()
        opt.zero_grad()
        (-ll).backward()
        opt.step()
        with torch.no_grad():
            params["log_beta"].clamp_(math.log(0.05), math.log(200.0))
            params["log_alpha"].clamp_(max=math.log(50.0))
        if it % 20 == 19 or it == iters - 1:
            with torch.no_grad():
                vll = float(hawkes_ll(params, Tva, s_va, K, sd).mean())
            if vll > best[0]:
                best = (vll, {k: v.detach().clone() for k, v in params.items()})
    log.info(f"[{'sdhawkes' if sd else 'hawkes'}] asset {a} val ll/event {best[0]:.4f} beta={math.exp(best[1]['log_beta']):.3f}")
    return best[1], best[0]


@torch.no_grad()
def hawkes_loglik(params, seq, tab, a, K, sd=False, dev="cuda"):
    T = hawkes_terms(seq, tab, a, K, dev)
    _, qidx, _, _ = type_layout(K)
    T["qidx"] = qidx.to(dev)
    grp = group_of(K).to(dev)
    if sd:
        s = SDHawkesModel.imb_bucket(T["q"], K)
        src = F.one_hot(s * N_GROUPS + grp[T["j"]], 3 * N_GROUPS).float()
    else:
        src = F.one_hot(grp[T["j"]], N_GROUPS).float()
    return hawkes_ll(params, T, src, K, sd).cpu().numpy()


# ============================================================================= KNN resampling
def build_knn(seqs: list[dict], K: int, n_centers=512, iters=25, dev="cuda", seed=0):
    torch.manual_seed(seed)
    _, _, kind, _ = type_layout(K)
    out = {"centers": [], "ptr": [], "members": [], "nj": [], "nv": [], "ndt": []}
    maxM = max(s["n"] for s in seqs)
    for s in seqs:
        q = torch.as_tensor(s["qpre"][1:], device=dev)          # state after event m = pre of m+1
        last = torch.as_tensor(s["j"][:-1], device=dev)
        x = torch.cat([torch.log1p(q), kind.to(dev)[last].float().unsqueeze(-1) * 0.5], -1)
        C = torch.as_tensor(x[torch.randperm(len(x), device=dev)[:n_centers]])
        for _ in range(iters):
            asg = torch.cdist(x, C).argmin(-1)
            Cn = torch.zeros_like(C).index_add_(0, asg, x)
            cnt = torch.bincount(asg, minlength=n_centers).float().clamp_min(1).unsqueeze(-1)
            C = torch.where(cnt > 1, Cn / cnt, C)
        asg = torch.cdist(x, C).argmin(-1)
        order = torch.argsort(asg)
        cnt = torch.bincount(asg, minlength=n_centers)
        ptr = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), torch.cumsum(cnt, 0)])
        # empty clusters: point to a random member of the nearest non-empty cluster (degenerate ok)
        members = F.pad(order, (0, maxM - len(order)))
        nj = F.pad(torch.as_tensor(s["j"][1:], device=dev), (0, maxM - len(order)))
        nv = F.pad(torch.as_tensor(s["v"][1:], device=dev), (0, maxM - len(order)))
        ndt = F.pad(torch.as_tensor(s["dt"][1:], device=dev), (0, maxM - len(order)))
        # move empty-cluster centres far away so they are never selected
        C = torch.where((cnt == 0).unsqueeze(-1), torch.full_like(C, 1e6), C)
        for k, v in (("centers", C), ("ptr", ptr), ("members", members), ("nj", nj), ("nv", nv), ("ndt", ndt)):
            out[k].append(v.cpu())
    return {k: torch.stack(v) for k, v in out.items()}


# ============================================================================= ABM parameters
def build_abm(tab: AssetTables, extras: dict, K: int) -> dict:
    """Zero-intelligence rates from the QR calibration; strategic components set as fixed
    fractions of the empirical flow (stylised, documented in AUDIT.md)."""
    A = len(tab.names)
    lamL, cC, m0 = np.zeros((A, K)), np.zeros((A, K)), np.zeros(A)
    for a, tk in enumerate(tab.names):
        cnt, tat = extras[tk]["counts"], extras[tk]["time_at"]
        T = tat.sum(1)                                    # time per level (both sides pooled)
        n = np.arange(tat.shape[1])
        for i in range(K):
            lamL[a, i] = (cnt[i] + cnt[K + i]).sum() / T[i]
            qint = (tat[i] * n).sum()                     # time-integral of queue size
            cC[a, i] = (cnt[2 * K + i] + cnt[3 * K + i]).sum() / max(qint, 1e-9)
        m0[a] = (cnt[4 * K] + cnt[4 * K + 1]).sum() / T[0] / 2.0
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    lamL_t = T(lamL)
    return {"lamL": lamL_t * 0.75, "cC": T(cC), "m0": T(m0) * 0.6, "k_mm": lamL_t[:, 0] * 0.25,
            "s_mm": torch.full((A,), 0.3), "k_pull": lamL_t[:, 0] * 0.05, "u_mm": T(m0) * 0.2,
            "Iscale": torch.full((A,), 30.0), "k_mom": T(m0) * 0.3, "k_f": T(m0) * 0.15,
            "sig_V": torch.full((A,), 0.15)}


# ============================================================================= occupancy table (E6)
def occupancy_table(tab: AssetTables, K: int, split="train", nb=61, low_mass=0.01) -> torch.Tensor:
    out = []
    for tk in tab.names:
        ev, _, _ = load_events(tk, split=split)
        sub = ev[ev["split"] == split]
        dur = np.r_[0.0, np.diff(sub["t"].values)].clip(0, 30)
        b1 = sub["n0"].values.clip(0, nb - 1)
        a1 = sub[f"n{K}"].values.clip(0, nb - 1)
        H = np.zeros((nb, nb))
        np.add.at(H, (b1, a1), dur)
        P = H / H.sum()
        order = np.argsort(P.ravel())
        cum = np.cumsum(P.ravel()[order])
        low = np.zeros(nb * nb)
        low[order[cum <= low_mass]] = 1.0
        out.append(low.reshape(nb, nb))
    return torch.as_tensor(np.array(out), dtype=torch.float32)


# ============================================================================= epsilon bootstrap
def epsilon_bootstrap(cfg, tab, asset_ids, base_val_ll: dict, dev="cuda", seed=123, reps=None):
    """Block bootstrap over 30-min training blocks: refit g, record validation LL drops.

    PDF: day-level bootstrap (95th percentile of the validation LL drop). With one sample day
    per asset we resample intraday blocks instead (documented deviation)."""
    rc, K, smx = cfg["residual"], cfg["data"]["K"], cfg["data"]["size_max"]
    lo, hi = cfg["data"]["splits"]["train"]
    blk = rc["bootstrap_block_sec"]
    edges = np.arange(lo, hi + 1, blk)
    rng = np.random.default_rng(seed)
    cap = rc.get("per_day_cap")
    va = [asset_sequence(tk, "val", K, smx, per_day_cap=cap) for tk in tab.names]
    va_seg = segment(va, asset_ids, rc["chunk"] * 8, dev)
    drops = {a: [] for a in asset_ids}
    if rc.get("bootstrap_unit") == "day":
        # v2: the design document's day-level bootstrap, possible now that there are several training days:
        # resample whole training days with replacement (each day capped like the main fit)
        from brace.data.itch import day_offsets, session_window
        t_lo, _ = session_window(cfg["data"])
        win = [(t_lo + o, t_lo + o + ln) for d, (o, ln) in zip(cfg["data"]["days"], day_offsets(cfg["data"]))
               if d["split"] == "train"]
        edges = np.array([w[0] for w in win] + [win[-1][1]])
    for r in (reps if reps is not None else range(rc["bootstrap_reps"])):
        seqs = []
        for tk in tab.names:
            parts = []
            for b in rng.integers(0, len(edges) - 1, size=len(edges) - 1):
                parts.append(asset_sequence(tk, "train", K, smx, t_range=(edges[b], edges[b + 1]), per_day_cap=cap))
            seqs.append({k: np.concatenate([p[k] for p in parts]) if k != "n" else sum(p["n"] for p in parts)
                         for k in parts[0]})
        net, _, _ = fit_rnn(cfg, tab, seqs, va, asset_ids, kind="qrr", b=rc["b"], epochs=rc["bootstrap_epochs"],
                            seed=1000 + r, dev=dev, verbose=False)
        per = eval_rnn(net, va_seg, tab, K, rc["b"], "qrr", per_asset=True)
        for a in asset_ids:
            drops[a].append(base_val_ll[a] - per[a])
        log.info(f"bootstrap rep {r}: drops { {a: round(drops[a][-1], 4) for a in asset_ids} }")
    eps = {a: float(max(np.percentile(drops[a], 95), 1e-4)) for a in asset_ids}
    return eps, drops
