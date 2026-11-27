"""Build any simulator family / execution environment from the saved calibration."""
from __future__ import annotations

import torch

from brace.sim.core import AssetTables
from brace.sim.env import ExecEnv
from brace.sim.models import (QRModel, QRRModel, ResidualNet, HawkesModel, SDHawkesModel, MDQRNet, MDQRModel,
                              KNNModel, ABMModel, RegimeModel)
from brace.utils.common import DATA_PROC

FAMILIES = ["qr", "qrr", "hawkes", "sdhawkes", "mdqr", "gen", "knn", "abm"]
_CACHE = {}


def load_params(name: str = "train", device="cuda") -> dict:
    key = (name, device)
    if key not in _CACHE:
        P = torch.load(DATA_PROC / f"sim_params_{name}.pt", map_location="cpu")
        P["tables"] = P["tables"].to(device)
        _CACHE[key] = P
    return _CACHE[key]


def _rnn(P, key, unconstrained=False, device="cuda"):
    sd = P[key]
    K = P["tables"].K
    net = ResidualNet(4 * K + 2, K, len(P["tables"].names), hidden=P["residual_hidden"], unconstrained=unconstrained)
    net.load_state_dict(sd)
    return net.to(device).eval()


def make_model(family: str, P: dict, device="cuda", scale: float = 1.0, b: float | None = None, **kw):
    K = P["tables"].K
    if family == "qr":
        return QRModel(scale=scale)
    if family in ("qrr", "qrr_adv"):
        return QRRModel(_rnn(P, "residual", device=device), b=P["residual_b"] if b is None else b, scale=scale,
                        agent_flag=kw.get("agent_flag", False))
    if family == "qrr_unbounded":
        return QRRModel(_rnn(P, "residual_unbounded", device=device), b=P["residual_unbounded_b"], scale=scale)
    if family == "qrr_notrade":
        return QRRModel(_rnn(P, "residual_notrade", device=device), b=P["residual_b"], scale=scale, trade_inputs=False)
    if family == "gen":
        return QRRModel(_rnn(P, "generative", unconstrained=True, device=device), use_qr=False, scale=scale)
    if family == "hawkes":
        return HawkesModel(P["hawkes"]["log_alpha"], P["hawkes"]["log_beta"], K, scale=scale)
    if family == "sdhawkes":
        h = P["sdhawkes"]
        return SDHawkesModel(h["log_mu"], h["log_alpha"], h["log_beta"], K)
    if family == "mdqr":
        net = MDQRNet(4 * K + 2, K, len(P["tables"].names))
        net.load_state_dict(P["mdqr"])
        return MDQRModel(net.to(device).eval())
    if family == "knn":
        k = P["knn"]
        return KNNModel(k["centers"], k["ptr"], k["members"], k["nj"], k["nv"], k["ndt"])
    if family == "abm":
        return ABMModel({kk: v.clone() for kk, v in P["abm"].items()})
    if family == "regime":
        r = P["regime"]
        return RegimeModel(P["hawkes"]["log_alpha"], P["hawkes"]["log_beta"], K, r["mult"], r["G"])
    raise ValueError(family)


def asset_indices(P: dict, names: list, B: int, device="cuda") -> torch.Tensor:
    ids = [P["tables"].names.index(n) for n in names]
    return torch.tensor(ids, device=device)[torch.arange(B, device=device) % len(ids)]


FILL_BASE = {"qrr_adv": "qrr", "qrr_agentflag": "qrr", "qrr_unbounded": "qrr", "qrr_notrade": "qrr"}


def fill_eta_tensor(cfg: dict, family: str, tab: AssetTables, device="cuda"):
    """Amendment A12: per-stock probability that a market buy reaching the policy's resting order trades with it
    (brace.exp.a12), when the study root's config names a fill calibration (v2.a12_fill_eta, a file in data/processed);
    None in every other study (the simulator is then unchanged). Stocks without a fit of their own (held-out stocks) take
    the family's pooled value."""
    name = (cfg.get("v2") or {}).get("a12_fill_eta")
    if not name:
        return None
    import json
    fam = FILL_BASE.get(family, family)
    cal = json.load(open(DATA_PROC / name))["eta"]
    if fam not in cal:
        raise KeyError(f"A12: no fill calibration for simulator family {family}")
    e = cal[fam]
    return torch.tensor([float(e["assets"].get(n, e["pooled"])) for n in tab.names], device=device)


def with_fill_eta(cfg: dict, family: str, tab: AssetTables, artifacts: dict | None, device="cuda"):
    """artifacts plus the A12 fill calibration of `family` (unchanged when the root has none or one is given)."""
    if artifacts and "fill_eta" in artifacts:
        return artifacts
    fe = fill_eta_tensor(cfg, family, tab, device)
    return artifacts if fe is None else {**(artifacts or {}), "fill_eta": fe}


def make_env(family: str, P: dict, cfg: dict, assets: list, B: int, seed: int = 0, model=None,
             tables: AssetTables | None = None, device="cuda", **kw) -> ExecEnv:
    tab = tables if tables is not None else P["tables"]
    m = model if model is not None else make_model(family, P, device=device, **{k: v for k, v in kw.items()
                                                                                 if k in ("scale", "b", "agent_flag")})
    env_kw = {k: v for k, v in kw.items() if k in ("T_sec", "q_frac", "kappa", "N", "artifacts", "score", "block",
                                                     "occupancy", "perturb", "burn_in", "use_graph")}
    art = with_fill_eta(cfg, family, tab, env_kw.get("artifacts"), device)
    if art is not None:
        env_kw["artifacts"] = art
    if env_kw.get("occupancy") is True:
        env_kw["occupancy"] = P["occupancy"]
    return ExecEnv(tab, m, B, asset_indices(P, assets, B, device), cfg, seed=seed, device=device, **env_kw)
