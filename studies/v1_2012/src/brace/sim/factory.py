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


def make_env(family: str, P: dict, cfg: dict, assets: list, B: int, seed: int = 0, model=None,
             tables: AssetTables | None = None, device="cuda", **kw) -> ExecEnv:
    tab = tables if tables is not None else P["tables"]
    m = model if model is not None else make_model(family, P, device=device, **{k: v for k, v in kw.items()
                                                                                 if k in ("scale", "b", "agent_flag")})
    env_kw = {k: v for k, v in kw.items() if k in ("T_sec", "q_frac", "kappa", "N", "artifacts", "score", "block",
                                                     "occupancy", "perturb", "burn_in", "use_graph")}
    if env_kw.get("occupancy") is True:
        env_kw["occupancy"] = P["occupancy"]
    return ExecEnv(tab, m, B, asset_indices(P, assets, B, device), cfg, seed=seed, device=device, **env_kw)
