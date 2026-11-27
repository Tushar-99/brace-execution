"""Simulator-side experiments: behaviour prior & kappa range, E0 (reproduction), E1 (fidelity),
E2 (agent-induced impact), E3 (adversary calibration and plausibility, go/no-go gate)."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from brace.adv.adversary import val_ll
from brace.baselines.schedules import SchedulePolicy
from brace.calib import fit as F_
from brace.calib.seqdata import asset_sequence, segment
from brace.eval import fidelity as FD
from brace.eval.impact import band_bounds, fit_power_law, impact_probe, roundtrip_probe
from brace.exp.common import (episode_draws, evaluate, kappa_range, load_policy, save_policy, train_sampler)
from brace.exp.methods import make_adversary
from brace.policy.cvar import cvar
from brace.policy.prior import fit_prior
from brace.sim.factory import load_params, make_env, make_model
from brace.stats import tests as ST
from brace.utils.common import CKPT, RESULTS, Timer, get_logger, load_json, run_record, save_json, set_seed

log = get_logger("sim_exp")
FIDELITY_FAMILIES = ["qr", "hawkes", "sdhawkes", "mdqr", "qrr", "gen", "knn", "abm"]


# ============================================================================= prior + kappa range
def fit_prior_job(cfg, seed=0):
    t = Timer()
    set_seed(seed)
    P = load_params("train")
    env = make_env("qrr", P, cfg, cfg["data"]["train_assets"], 1024, seed=777)
    # provisional kappa range for the sampler (kappa only enters observations here)
    s = train_sampler(cfg)
    net, summary = fit_prior(env, s, n_batches=4, epochs=40, temperature=cfg["policy"]["awr_temperature"], seed=seed)
    save_policy(CKPT / "prior.pt", "prior", {"d_obs": env.OBS_DIM, "n_actions": env.n_actions},
                state=net.state_dict(), meta={"experts": summary})
    cv = [v["cvar_hs"] for v in summary.values()]
    k_lo = 0.9 * min(cv)
    k_hi = 1.2 * summary["twap_mo"]["cvar_hs"]
    if k_hi <= k_lo:
        k_hi = k_lo * 1.5
    kr = {"k_lo": float(k_lo), "k_hi": float(k_hi), "k_ref": float(0.5 * (k_lo + k_hi)), "experts": summary,
          "source": "CVaR_0.95 of expert costs in nominal QR-R (training-period calibration)"}
    save_json(kr, RESULTS / "prior" / "kappa_range.json")
    run_record("calls", "prior", cfg, "done", {"time_sec": t()})
    log.info(f"prior fitted: kappa range {kr['k_lo']:.2f}-{kr['k_hi']:.2f}")
    return kr


# ============================================================================= E0
def e00(cfg):
    """QR calibration curves + recovery test; DDQN-in-QR reproduction is a separate training job."""
    t = Timer()
    P = load_params("train")
    tab = P["tables"]
    K = tab.K
    out = {"assets": tab.names, "lam": tab.lam_qr.cpu().numpy().tolist(), "theta": tab.theta.cpu().tolist(),
           "theta_reinit": tab.theta_reinit.cpu().tolist(), "c_stab": tab.c_stab.cpu().tolist(),
           "n_med": tab.n_med.cpu().tolist()}
    # recovery test: re-estimate L1 intensities from simulated QR events (stabilisation off -> pure tables)
    rec = {}
    for a, tk in enumerate(tab.names):
        env = make_env("qr", P, cfg, [tk], 256, seed=99)
        streams = FD.sim_stream(env, 300.0, record_len=int(tab.event_rate[a].item() * 300 * 1.6) + 512)
        lam_hat = np.zeros((4 * K + 2, 31))
        tim = np.zeros(31)
        cnt = np.zeros((4 * K + 2, 31))
        for s_ in streams:
            if len(s_["j"]) < 3:
                continue
            nb = np.where(s_["b1"] > 1e-9, np.maximum(1, np.round(s_["b1"])), 0).clip(0, 30).astype(int)
            # pre-event state of event n = recorded post state of event n-1
            pre = np.r_[nb[0], nb[:-1]]
            np.add.at(tim, pre, s_["dt"])
            jj = s_["j"]
            for typ in (0, 2 * K, 4 * K):               # L_bid1, C_bid1, M_bid
                m = jj == typ
                np.add.at(cnt[typ], pre[m], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            for typ in (0, 2 * K, 4 * K):
                lam_hat[typ] = np.where(tim > 5, cnt[typ] / tim, np.nan)
        lam_true = tab.lam_qr[a].cpu().numpy()[:, :31].copy()
        nm, c = float(tab.n_med[a]), float(tab.c_stab[a])
        n = np.arange(31)
        lam_true[2 * K] *= 1 + c * np.maximum(n - nm, 0) / nm
        ok = np.isfinite(lam_hat[0]) & (tim > 30)
        rel = {f"type{typ}": float(np.nanmedian(np.abs(lam_hat[typ][ok] - lam_true[typ][ok]) / np.maximum(lam_true[typ][ok], 1e-3)))
               for typ in (0, 2 * K, 4 * K)}
        rec[tk] = {"lam_hat": lam_hat[[0, 2 * K, 4 * K]].tolist(), "lam_true": lam_true[[0, 2 * K, 4 * K]].tolist(),
                   "time_at": tim.tolist(), "median_rel_err": rel}
    out["recovery"] = rec
    out["theta_fit"] = load_json(RESULTS / "calibration" / "calibration_report.json").get("theta_fit")
    save_json(out, RESULTS / "e00" / "qr_calibration.json")
    run_record("calls", "e00", cfg, "done", {"time_sec": t()})
    return out


def e00_ddqn_eval(cfg, seeds=(0, 1, 2)):
    """Reproduction check: DDQN (market orders) trained in QR beats TWAP in QR (Espana et al. 2025)."""
    from brace.exp.methods import policy_path, run_id_of
    env = make_env("qr", load_params("train"), cfg, cfg["data"]["train_assets"], 2048, seed=4242)
    draws = episode_draws(cfg, 2048, seed=4242)
    tw = evaluate(SchedulePolicy("twap", 0), env, draws)
    res = {"twap_mean_hs": float(tw.is_hs.mean())}
    gains = []
    for s in seeds:
        pol = load_policy(policy_path(run_id_of("ddqn_mo", "qr", s)))
        d = evaluate(pol, env, draws)
        gains.append(float((tw.is_hs - d.is_hs).mean()))
        res[f"seed{s}_mean_hs"] = float(d.is_hs.mean())
    m, lo, hi = ST.bootstrap_ci(np.array(gains))
    res.update({"gain_hs_per_seed": gains, "gain_mean": m, "gain_ci": [lo, hi],
                "reproduced": bool(lo > 0), "note": "seed-level bootstrap CI of DDQN gain over TWAP (hs)"})
    save_json(res, RESULTS / "e00" / "ddqn_reproduction.json")
    run_record("calls", "e00_ddqn", cfg, "done", {})
    return res


# ============================================================================= E1
def e01(cfg, seconds=300.0, B=128):
    t = Timer()
    P = load_params("train")
    tab = P["tables"]
    K = tab.K
    nT = 4 * K + 2
    dev = "cuda"
    assets = cfg["data"]["assets"]
    aid = list(range(len(assets)))
    smx = cfg["data"]["size_max"]
    te = [asset_sequence(tk, "test", K, smx, per_day_cap=cfg["residual"].get("per_day_cap")) for tk in assets]
    # ---------------- held-out log-likelihood per event (intensity models)
    ll = {}
    ll["qr"] = {tk: F_.qr_loglik(tab, te[a], a, K) for a, tk in enumerate(assets)}
    # reference: QR tables WITHOUT the stationarity correction (better likelihood, non-stationary simulator)
    tab0 = tab.clone()
    tab0.c_stab.zero_()
    ll["qr_unstab"] = {tk: F_.qr_loglik(tab0, te[a], a, K) for a, tk in enumerate(assets)}
    ll["hawkes"] = {tk: F_.hawkes_loglik({"log_alpha": P["hawkes"]["log_alpha"][a].to(dev), "log_beta": P["hawkes"]["log_beta"][a].to(dev)},
                                         te[a], tab, a, K) for a, tk in enumerate(assets)}
    ll["sdhawkes"] = {tk: F_.hawkes_loglik({"log_alpha": P["sdhawkes"]["log_alpha"][a].reshape(18, -1).to(dev),
                                            "log_beta": P["sdhawkes"]["log_beta"][a].to(dev),
                                            "log_mu": P["sdhawkes"]["log_mu"][a].to(dev)}, te[a], tab, a, K, sd=True)
                      for a, tk in enumerate(assets)}
    md = make_model("mdqr", P).net
    ll["mdqr"] = {tk: F_.mdqr_loglik(md, tab, te[a], a, K) for a, tk in enumerate(assets)}
    for fam, key, kind in (("qrr", "residual", "qrr"), ("gen", "generative", "gen")):
        net = make_model(fam, P).net
        ll[fam] = {}
        for a, tk in enumerate(assets):
            L = 2048
            seg = segment([te[a]], [a], L, dev)
            arr = F_.eval_rnn(net, seg, tab, K, P["residual_b"], kind, return_all=True).cpu().numpy().reshape(-1)
            ll[fam][tk] = arr
    # paired block bootstrap (5-minute blocks of the test period) of QR-R minus QR / MDQR
    ll_tab, tests = [], []
    for tk_i, tk in enumerate(assets):
        tt = te[tk_i]["t"]
        for fam in ll:
            x = ll[fam][tk]
            ll_tab.append({"family": fam, "asset": tk, "ll_per_event": float(np.mean(x)), "n": len(x)})
        for ref in ("qr", "qr_unstab", "mdqr", "hawkes"):
            n = min(len(ll["qrr"][tk]), len(ll[ref][tk]))
            d = ll["qrr"][tk][:n] - ll[ref][tk][:n]
            blk = ((tt[:n] - tt[0]) // 300).astype(int)
            bm = np.array([d[blk == b].mean() for b in np.unique(blk)])
            m, lo, hi = ST.bootstrap_ci(bm, n=5000)
            p = 2 * min((bm > 0).mean(), (bm < 0).mean()) if len(bm) > 1 else np.nan
            _, pw = ST.wilcoxon(bm)
            tests.append({"asset": tk, "contrast": f"qrr-{ref}", "mean": m, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": pw,
                          "n_blocks": len(bm)})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = ST.holm(tests["p_wilcoxon"].values)
    # ---------------- stylised-fact distances and discriminator, all simulator families
    real = {tk: FD.real_stream(tk, "test", K) for tk in assets}
    dist_rows = []
    for fam in FIDELITY_FAMILIES:
        for a, tk in enumerate(assets):
            env = make_env(fam, P, cfg, [tk], B, seed=31 + a)
            rl = int(tab.event_rate[a].item() * seconds * 2.5) + 1024
            ss_ = FD.sim_stream(env, seconds, rl)
            sim = FD.concat_streams(ss_)
            rs = FD.concat_streams([real[tk]])
            d = FD.distances(rs, sim, nT)
            d["disc_auc"] = FD.discriminator_auc(rs, sim)
            d["events_per_sec"] = float(np.mean([len(s["j"]) for s in ss_]) / seconds)
            d.update({"family": fam, "asset": tk})
            dist_rows.append(d)
            log.info(f"E1 {fam} {tk}: {d}")
    dist = pd.DataFrame(dist_rows)
    real_rates = {tk: float(len(real[tk]["j"]) / (real[tk]["t"][-1] - real[tk]["t"][0])) for tk in assets}
    out = RESULTS / "e01"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ll_tab).to_csv(out / "heldout_ll.csv", index=False)
    tests.to_csv(out / "ll_tests.csv", index=False)
    dist.to_csv(out / "stylised_distances.csv", index=False)
    save_json({"real_event_rates": real_rates, "time_sec": t()}, out / "meta.json")
    run_record("calls", "e01", cfg, "done", {"time_sec": t()})


# ============================================================================= E2
def e02(cfg, B=1000):
    t = Timer()
    P = load_params("train")
    phis = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    rows, fits, decay, rts = [], [], [], []
    for fam in FIDELITY_FAMILIES:
        for kind in ("twap", "pov"):
            env = make_env(fam, P, cfg, cfg["data"]["train_assets"], B, seed=55)
            I, ph, path = impact_probe(env, phis, kind=kind, decay_epochs=5 if kind == "twap" else 0)
            I, ph = I.cpu().numpy(), ph.cpu().numpy()
            f = fit_power_law(ph, I, n_boot=1000)
            fits.append({"family": fam, "kind": kind, **{k: v for k, v in f.items() if k != "means"}})
            for p_ in phis:
                m = ph == p_
                mm, lo, hi = ST.bootstrap_ci(I[m], n=2000)
                rows.append({"family": fam, "kind": kind, "phi": p_, "impact": mm, "ci_lo": lo, "ci_hi": hi})
            if kind == "twap":
                pth = path.cpu().numpy()
                for p_ in phis:
                    m = ph == p_
                    peak = pth[m, 0].mean()
                    decay.append({"family": fam, "phi": p_, "path": (pth[m].mean(0) / (peak if abs(peak) > 1e-9 else 1)).tolist()})
        env_rt = make_env(fam, P, cfg, cfg["data"]["train_assets"], 512, seed=56)
        rt = roundtrip_probe(env_rt).cpu().numpy()
        m, lo, hi = ST.bootstrap_ci(rt, n=2000)
        rts.append({"family": fam, "rt_mean_ticks": m, "ci_lo": lo, "ci_hi": hi, "no_arbitrage": bool(m >= 0)})
        log.info(f"E2 {fam}: {fits[-2]} rt={m:.3f}")
    lo_b, hi_b = band_bounds(np.array(phis), cfg["impact_band"])
    out = RESULTS / "e02"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "impact_curves.csv", index=False)
    fits = pd.DataFrame(fits)
    dr = cfg["impact_band"]
    fits["H1b_delta_overlap"] = [bool(isinstance(c, list) and c[0] <= dr["delta_hi"] and c[1] >= dr["delta_lo"]) for c in fits.delta_ci]
    fits.to_json(out / "power_law_fits.json", orient="records", indent=1)
    pd.DataFrame(rts).to_csv(out / "roundtrip.csv", index=False)
    save_json({"decay": decay, "band": {"phi": phis, "lo": lo_b.tolist(), "hi": hi_b.tolist()}}, out / "decay_band.json")
    run_record("calls", "e02", cfg, "done", {"time_sec": t()})


# ============================================================================= E3
def e03_config(cfg, variant="revised", eps_mult=1.0, fam="qrr", updates=12, seed=0, tag=None, out_dir="e03"):
    """Train one adversary against the fixed nominal (prior) policy; measure harm and plausibility."""
    t = Timer()
    set_seed(seed)
    tag = tag or f"{variant}_eps{eps_mult}_{fam}"
    P = load_params("train")
    K = P["tables"].K
    dev = "cuda"
    assets = cfg["data"]["train_assets"]
    nominal = load_policy(CKPT / "prior_policy.pt") if (CKPT / "prior_policy.pt").exists() else None
    from brace.exp.common import build_ac
    from brace.policy.ppo import NeuralPolicy
    if nominal is None:
        nominal = _prior_as_policy()
    model = make_model(fam, P)
    adv = make_adversary(cfg, P, model, variant if variant != "none" else "none", assets, dev, seed, eps_mult=eps_mult)
    kr = kappa_range()
    draws_tr = episode_draws(cfg, adv.score_env.B, seed=900 + seed, kappa=kr["k_ref"])

    class Fixed:
        sampler = None

        def eval_policy(self):
            return nominal
    fx = Fixed()
    hist = []
    for u in range(updates):
        T, q, k = (x.to(dev) for x in draws_tr)
        adv.score_env.T, adv.score_env.q_frac, adv.score_env.kappa = T, q, k
        st = adv.update(fx, u)
        hist.append(st)
        log.info(f"E3 {tag} update {u}: {st}")
    # ---- harm: nominal policy under adversarial vs nominal g (CRN)
    draws = episode_draws(cfg, 2048, seed=4243, kappa=kr["k_ref"])
    env_adv = make_env(fam, P, cfg, assets, 2048, seed=4243, model=model)
    c_adv = evaluate(nominal, env_adv, draws)
    Phi = adv.Phi.clone()
    adv.Phi.zero_()
    c_nom = evaluate(nominal, env_adv, draws)
    adv.Phi.copy_(Phi)
    harm = c_adv.is_hs.values - c_nom.is_hs.values
    hm, hlo, hhi = ST.bootstrap_ci(harm, n=5000)
    # ---- plausibility: LL drop, stylised distances vs real validation data, impact band
    ll_now = val_ll(adv.cache, adv.Phi, adv.model.b, adv.n_assets).cpu().numpy()
    drop = (adv.base_ll.cpu().numpy() - ll_now)
    eps = (adv.eps * adv.eps_mult).cpu().numpy()
    names = P["tables"].names
    ids = [names.index(a) for a in assets]
    sf = []
    for a_i, tk in zip(ids, assets):
        real = FD.concat_streams([FD.real_stream(tk, "val", K)])
        e = make_env(fam, P, cfg, [tk], 96, seed=77, model=model)
        rl = int(P["tables"].event_rate[a_i].item() * 300 * 2.5) + 1024
        simA = FD.concat_streams(FD.sim_stream(e, 300.0, rl))
        adv.Phi.zero_()
        e2 = make_env(fam, P, cfg, [tk], 96, seed=77, model=model)
        simN = FD.concat_streams(FD.sim_stream(e2, 300.0, rl))
        adv.Phi.copy_(Phi)
        dA, dN = FD.distances(real, simA, 4 * K + 2), FD.distances(real, simN, 4 * K + 2)
        kk = ["log_dt", "depth_best", "imbalance", "returns_1m", "size", "type_l1"]
        sf.append({"asset": tk, "adv": float(np.nanmean([dA[k] for k in kk])), "nom": float(np.nanmean([dN[k] for k in kk]))})
    sf_rel = float(np.mean([(r["adv"] - r["nom"]) / max(r["nom"], 1e-9) for r in sf]))
    penv = make_env(fam, P, cfg, assets, 500, seed=78, model=model)
    phis = [3e-4, 1e-3, 3e-3, 1e-2]
    I, ph, _ = impact_probe(penv, phis)
    I, ph = I.cpu().numpy(), ph.cpu().numpy()
    lo, hi = band_bounds(np.array(phis), cfg["impact_band"])
    means = [float(I[ph == p].mean()) for p in phis]
    in_band = [bool(lo[i] <= means[i] <= hi[i]) for i in range(len(phis))]
    rt = float(roundtrip_probe(make_env(fam, P, cfg, assets, 256, seed=79, model=model)).mean())
    res = {"tag": tag, "variant": variant, "eps_mult": eps_mult, "family": fam, "b": float(model.b),
           "harm_mean_hs": hm, "harm_ci": [hlo, hhi], "cost_nominal_hs": float(c_nom.is_hs.mean()),
           "cost_adv_hs": float(c_adv.is_hs.mean()), "cvar_nominal_hs": cvar(c_nom.is_hs.values, 0.95),
           "cvar_adv_hs": cvar(c_adv.is_hs.values, 0.95), "ll_drop_per_asset": drop.tolist(), "eps_per_asset": eps.tolist(),
           "ll_drop_train_assets": float(drop[ids].mean()), "eps_train_assets": float(eps[ids].mean()),
           "within_eps": bool((drop[ids] <= eps[ids] + 1e-6).all()), "stylised": sf, "stylised_rel_increase": sf_rel,
           "impact_means": means, "impact_in_band": in_band, "impact_band_lo": lo.tolist(), "impact_band_hi": hi.tolist(),
           "roundtrip_ticks": rt, "history": hist, "phi_norm": float(adv.Phi.norm()), "time_sec": t()}
    pre = "e03" if out_dir == "e03" else out_dir.replace("/", "_")      # follow-up runs (FU4) kept apart
    save_json(res, RESULTS / out_dir / f"{tag}_s{seed}.json")
    torch.save(adv.state_dict(), CKPT / "adversaries" / f"{pre}_{tag}_s{seed}.pt") if (CKPT / "adversaries").mkdir(parents=True, exist_ok=True) is None else None
    run_record("calls", f"{pre}_{tag}_s{seed}", cfg, "done", {"time_sec": t()})
    return res


def _prior_as_policy():
    """The frozen behaviour prior as a stand-alone (greedy) policy: the 'nominal policy' of E3."""
    from brace.policy.networks import PriorNet
    a = torch.load(CKPT / "prior.pt", map_location="cuda")
    net = PriorNet(a["spec"]["d_obs"], a["spec"]["n_actions"]).cuda()
    net.load_state_dict(a["state"])
    net.eval()

    class PriorPolicy:
        def reset(self, env):
            self.obs = []

        def act(self, env, obs):
            self.obs.append(obs)
            with torch.no_grad():
                lg, _ = net(torch.stack(self.obs, 1))
            return lg[:, -1].argmax(-1)
    return PriorPolicy()
