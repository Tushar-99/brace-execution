"""End-to-end calibration of all simulator families (training split only), plus the test-period
and high-volatility evaluation simulators. Writes data/processed/sim_params_{train,test,hivol}.pt
and results/calibration/*.json."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from brace.calib import fit as F_
from brace.calib.seqdata import asset_sequence
from brace.data.lobster import load_events
from brace.sim.core import AssetTables
from brace.utils.common import DATA_PROC, RESULTS, get_logger, save_json, set_seed, config_hash

log = get_logger("calib.pipeline", RESULTS.parent / "logs" / "calibration.log")


def _hivol_events(cfg) -> dict:
    """Mark the top-quartile realised-volatility 5-minute windows of the TEST split as 'hivol'."""
    out = {}
    lo, hi = cfg["data"]["splits"]["test"]
    for tk in cfg["data"]["assets"]:
        # v2: only the test rows, and only the columns the tables use (all 16 event frames are held at once: with every
        # column this exceeded the 48 GB of the DGX slice job and was killed without a message on 2026-11-18)
        ev, meta, _ = load_events(tk, split="test", columns=F_.TABLE_COLS)
        ev = ev.copy()
        p = ev["pref_pre"].values + ev["dpref"].values
        t = ev["t"].values
        edges = np.arange(lo, hi + 1, 300)
        rv = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (t >= a) & (t < b)
            rv.append(np.sum(np.diff(p[m]) ** 2) if m.sum() > 2 else 0.0)
        thr = np.quantile(rv, 0.75)
        sel = np.zeros(len(ev), dtype=bool)
        for (a, b), r in zip(zip(edges[:-1], edges[1:]), rv):
            if r >= thr:
                sel |= (t >= a) & (t < b)
        ev.loc[sel, "split"] = "hivol"
        out[tk] = ev
    return out


def build_tables_override(cfg, split, events: dict):
    """build_tables with pre-modified event frames (monkeypatch load_events)."""
    from brace.data.lobster import load_meta
    orig = F_.load_events
    F_.load_events = lambda tk, **kw: (events[tk], *load_meta(tk))
    try:
        return F_.build_tables(cfg, split=split)
    finally:
        F_.load_events = orig


FITS = DATA_PROC / "fits"
ALL_STEPS = ["residual", "residual_unbounded", "residual_notrade", "generative", "mdqr", "hawkes", "knn_abm_occ",
             "boot0", "boot1"]


def run_step(st, cfg, tab, ex, dev):
    """One cached calibration step -> data/processed/fits/<step>.pt (skipped if present)."""
    FITS.mkdir(parents=True, exist_ok=True)
    out = FITS / f"{st}.pt"
    if out.exists():
        return
    K, smx, rc = cfg["data"]["K"], cfg["data"]["size_max"], cfg["residual"]
    assets = cfg["data"]["assets"]
    aid = list(range(len(assets)))
    cap = rc.get("per_day_cap")                      # v2: bounded calibration cost on 10 training days
    tr = [asset_sequence(tk, "train", K, smx, per_day_cap=cap) for tk in assets]
    va = [asset_sequence(tk, "val", K, smx, per_day_cap=cap) for tk in assets]
    tabg = tab.to(dev)
    t0 = time.time()
    if st in ("residual", "residual_unbounded", "residual_notrade", "generative"):
        kw = {"residual": dict(kind="qrr", b=rc["b"], seed=0), "residual_unbounded": dict(kind="qrr", b=8.0, seed=1),
              "residual_notrade": dict(kind="qrr", b=rc["b"], seed=2, mask_trades=True),
              "generative": dict(kind="gen", seed=3)}[st]
        net, vll, hist = F_.fit_rnn(cfg, tabg, tr, va, aid, dev=dev, **kw)
        res = {"state": {k: v.cpu() for k, v in net.state_dict().items()}, "val_ll": vll, "hist": hist}
        if st == "residual":
            res["base_val_ll"] = F_.eval_rnn(net, F_.segment(va, aid, rc["chunk"] * 8, dev), tabg, K, rc["b"], "qrr",
                                             per_asset=True)
    elif st == "mdqr":
        net, vll = F_.fit_mdqr(cfg, tabg, tr, va, aid, dev=dev)
        res = {"state": {k: v.cpu() for k, v in net.state_dict().items()}, "val_ll": vll}
    elif st == "hawkes":
        la, lb, sm, sa, sb, v1s, v2s = [], [], [], [], [], {}, {}
        for a in aid:
            ph, v1 = F_.fit_hawkes(tr[a], va[a], tabg, a, K, sd=False, dev=dev)
            la.append(ph["log_alpha"].cpu()); lb.append(ph["log_beta"].cpu())
            ps, v2 = F_.fit_hawkes(tr[a], va[a], tabg, a, K, sd=True, dev=dev)
            sm.append(ps["log_mu"].cpu()); sa.append(ps["log_alpha"].cpu().view(3, 6, -1)); sb.append(ps["log_beta"].cpu())
            v1s[assets[a]], v2s[assets[a]] = v1, v2
        res = {"hawkes": {"log_alpha": torch.stack(la), "log_beta": torch.stack(lb)},
               "sdhawkes": {"log_mu": torch.stack(sm), "log_alpha": torch.stack(sa), "log_beta": torch.stack(sb)},
               "hawkes_val_ll": v1s, "sdhawkes_val_ll": v2s}
    elif st == "knn_abm_occ":
        nk = cfg["sim"].get("knn_max_events")          # cap for multi-day data (k-means over all events needs too much GPU memory)
        trk = tr if not nk else [{k: (v[:nk] if isinstance(v, np.ndarray) else min(v, nk)) for k, v in s.items()} for s in tr]
        res = {"knn": F_.build_knn(trk, K, dev=dev), "abm": F_.build_abm(tab, ex, K), "occupancy": F_.occupancy_table(tab, K)}
    elif st.startswith("boot"):
        while not (FITS / "residual.pt").exists():          # needs the fitted residual (other worker)
            time.sleep(20)
        base = torch.load(FITS / "residual.pt")["base_val_ll"]
        part = int(st[4:])
        reps = cfg["residual"]["bootstrap_reps"]
        eps, drops = F_.epsilon_bootstrap(cfg, tabg, aid, base, dev=dev, seed=123 + 1000 * part, reps=range(part, reps, 2))
        res = {"drops": drops}
    res["time_sec"] = time.time() - t0
    tmp = out.with_suffix(".tmp")
    torch.save(res, tmp)
    tmp.replace(out)
    log.info(f"step {st} done in {res['time_sec']:.0f}s")


def assemble_train(cfg, tab, report):
    rc = cfg["residual"]
    assets = cfg["data"]["assets"]
    aid = list(range(len(assets)))
    L = {st: torch.load(FITS / f"{st}.pt") for st in ALL_STEPS}
    P = {"tables": tab, "residual_hidden": rc["hidden"], "residual_b": rc["b"], "residual_unbounded_b": 8.0}
    for st in ("residual", "residual_unbounded", "residual_notrade", "generative", "mdqr"):
        P[st] = L[st]["state"]
    P["hawkes"], P["sdhawkes"] = L["hawkes"]["hawkes"], L["hawkes"]["sdhawkes"]
    P.update({k: L["knn_abm_occ"][k] for k in ("knn", "abm", "occupancy")})
    P["regime"] = {"mult": torch.tensor([[1.25, 0.9, 0.6], [1.0, 1.0, 1.0], [0.75, 1.3, 2.2]]),
                   "G": (torch.ones(3, 3) - 3 * torch.eye(3)) * (1.0 / 240.0) / 2.0}
    base = L["residual"]["base_val_ll"]
    drops = {a: list(L["boot0"]["drops"].get(a, [])) + list(L["boot1"]["drops"].get(a, [])) for a in aid}
    eps = {a: float(max(np.percentile(drops[a], 95), 1e-4)) for a in aid}
    P["eps"] = torch.tensor([eps[a] for a in aid])
    P["base_val_ll"] = torch.tensor([base[a] for a in aid])
    report.update({"residual": {"val_ll": L["residual"]["val_ll"], "hist": L["residual"]["hist"]},
                   "residual_unbounded_val_ll": L["residual_unbounded"]["val_ll"],
                   "residual_notrade_val_ll": L["residual_notrade"]["val_ll"], "generative_val_ll": L["generative"]["val_ll"],
                   "mdqr_val_ll": L["mdqr"]["val_ll"], "hawkes_val_ll": L["hawkes"]["hawkes_val_ll"],
                   "sdhawkes_val_ll": L["hawkes"]["sdhawkes_val_ll"], "epsilon": {assets[a]: eps[a] for a in aid},
                   "epsilon_drops": {assets[a]: drops[a] for a in aid}, "base_val_ll": {assets[a]: base[a] for a in aid},
                   "fit_times_sec": {st: L[st]["time_sec"] for st in ALL_STEPS}})
    torch.save(P, DATA_PROC / "sim_params_train.pt")
    log.info("assembled sim_params_train.pt")


def _train_theta():
    import json
    from brace.utils.common import RESULTS
    p = RESULTS / "calibration" / "theta_fit_train.json"
    return json.load(open(p)) if p.exists() else None


def run(cfg: dict, dev="cuda", parts=("train", "test", "hivol")):
    t0 = time.time()
    set_seed(0)
    K, smx = cfg["data"]["K"], cfg["data"]["size_max"]
    rc = cfg["residual"]
    assets = cfg["data"]["assets"]
    aid = list(range(len(assets)))
    report = {"config_hash": config_hash(cfg)}

    if "train" in parts or any(p_.startswith("step:") for p_ in parts):
        steps = [p_[5:] for p_ in parts if p_.startswith("step:")] or ALL_STEPS
        tab, ex = F_.build_tables(cfg, "train")
        report["theta_fit"] = F_.fit_theta(tab, ex, cfg, dev=dev, cache_name="train")
        for st in steps:
            run_step(st, cfg, tab, ex, dev)
        if all((FITS / f"{st}.pt").exists() for st in ALL_STEPS):
            assemble_train(cfg, tab, report)

    for part in [p_ for p_ in parts if p_ == "test" or p_.startswith("eval:")]:
        # "test" as in the original study; "eval:<split>" builds sim_params_<split>.pt the same way for another
        # evaluation split (e.g. eval:oot, out-of-time days of the Nasdaq 2025 study)
        sname = "test" if part == "test" else part[5:]
        P = torch.load(DATA_PROC / "sim_params_train.pt")
        tab_t, ex_t = F_.build_tables(cfg, sname)
        report[f"theta_fit_{sname}"] = F_.fit_theta(tab_t, ex_t, cfg, dev=dev, rounds=1, cache_name=sname, fixed_from=_train_theta())
        te = [asset_sequence(tk, sname, K, smx, per_day_cap=rc.get("per_day_cap")) for tk in assets]
        # residual fine-tuned on the test period (the "nominal QR-R calibrated to test period", E4)
        half = [{k: (v[: v.shape[0] * 4 // 5] if isinstance(v, np.ndarray) else int(v * 4 // 5)) for k, v in s.items()} for s in te]
        rest = [{k: (v[v.shape[0] * 4 // 5:] if isinstance(v, np.ndarray) else int(v - v * 4 // 5)) for k, v in s.items()} for s in te]
        net_t, vll_t, _ = F_.fit_rnn(cfg, tab_t.to(dev), half, rest, aid, kind="qrr", b=rc["b"], epochs=3, dev=dev,
                                     seed=5, init_state=P["residual"])
        Pt = dict(P)
        Pt["tables"] = tab_t
        Pt["residual"] = {k: v.cpu() for k, v in net_t.state_dict().items()}
        torch.save(Pt, DATA_PROC / f"sim_params_{sname}.pt")
        report[f"{sname}_residual_val_ll"] = vll_t
        log.info(f"saved {sname} params ({time.time() - t0:.0f}s)")

    if "val" in parts:                       # validation-period simulators (E12 sensitivity, model selection)
        P = torch.load(DATA_PROC / "sim_params_train.pt")
        tab_v, ex_v = F_.build_tables(cfg, "val")
        report["theta_fit_val"] = F_.fit_theta(tab_v, ex_v, cfg, dev=dev, rounds=1, cache_name="val", fixed_from=_train_theta())
        Pv = dict(P)
        Pv["tables"] = tab_v
        torch.save(Pv, DATA_PROC / "sim_params_val.pt")
        log.info(f"saved val params ({time.time() - t0:.0f}s)")

    if "hivol" in parts:
        P = torch.load(DATA_PROC / "sim_params_train.pt")
        evs = _hivol_events(cfg)
        tab_h, ex_h = build_tables_override(cfg, "hivol", evs)
        report["theta_fit_hivol"] = F_.fit_theta(tab_h, ex_h, cfg, dev=dev, rounds=1, cache_name="hivol", fixed_from=_train_theta())
        Ph = dict(P)
        Ph["tables"] = tab_h
        torch.save(Ph, DATA_PROC / "sim_params_hivol.pt")
        log.info(f"saved hivol params ({time.time() - t0:.0f}s)")

    report["elapsed_sec"] = time.time() - t0
    prev = {}
    p = RESULTS / "calibration" / "calibration_report.json"
    if p.exists():
        import json
        prev = json.load(open(p))
    prev.update(report)
    save_json(prev, p)
    return report
