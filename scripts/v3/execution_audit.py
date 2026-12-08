"""Run the frozen W1c policy and TWAP with fitted depth recovery and simulated risk controls."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from brace.v3.depth import make_deep_sim_class
from brace.v3.execution import ReplayLimits, child_decision, paced_child, residual_depth, walk_depth
from eval_deep import build_env


def audit_class(base, lives, scenario):
    class AuditSim(base):
        price_market = staticmethod(walk_depth)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Supply from the known opening snapshot replaces the study's full-window
            # average solely for hypothetical liquidity beyond the tenth level.
            self.lvl_size = self.R_q0[:, :self.K].mean(1).clamp_min(1e-3)
            self.life = torch.tensor([float(lives[k]["half_life_seconds"]) for k in self.tab.names],
                                     device=self.dev)[self.asset]
            self.limits = ReplayLimits(0.2, 5.0)

        def reset(self):
            super().reset()
            self.halted = torch.zeros_like(self.asset, dtype=torch.bool)
            self.counts = {k: torch.zeros_like(self.asset) for k in ("halt", "stale", "size", "accepted")}
            self.parent = None
            return self

        def outstanding_volume(self, size):
            return residual_depth(self.D, self.t - self.tD, self.life)

        def admit(self, size, mask):
            if scenario == "calibrated":
                self.counts["accepted"] += mask
                return mask
            ptr = self.mst["ptr"]
            # A snapshot without a timestamp carries unknown age until the first event.
            age = torch.where(ptr > self.R_start, self.t - self.R_t[(ptr - 1).clamp_min(0)], torch.inf)
            results = child_decision(size, mask, self.ag_inv - self.ag_vol, self.parent, age, self.halted, self.limits)
            for key, x in results.items():
                self.counts[key] += x
            return results["accepted"]

        def agent_market(self, size, mask, max_walk=12):
            # Masked non-finite quantities must also be zero before reaching book arithmetic.
            allowed = self.admit(size, mask)
            super().agent_market(torch.where(allowed, size, 0.0), allowed, max_walk=max_walk)

        def agent_limit(self, size, level, mask):
            allowed = self.admit(size, mask)
            super().agent_limit(torch.where(allowed, size, 0.0), level, allowed)

    return AuditSim


def run(policy, env, draws, scenario):
    env.sim._n_resets = -1
    env.T, env.q_frac, env.kappa = (x.to(env.dev) for x in draws)
    env.reset()
    sim = env.sim
    sim.parent = env.Q.clone()
    policy.reset(env)
    obs = env.obs()
    peak = torch.zeros_like(env.Q)
    halted_fill = None
    for epoch in range(env.N):
        if scenario == "halt" and epoch == env.N // 2:
            sim.halted.fill_(True)
            sim.agent_cancel()
            halted_fill = sim.fill_vol.clone()
        action = policy.act(env, obs)
        if scenario == "paced":
            action = paced_child(action, env, sim.limits.max_child_fraction)
        obs, _, _, _ = env.step(action)
        peak = torch.maximum(peak, (env.Q - sim.fill_vol - sim.ag_inv).abs() / env.Q)
        if (not torch.isfinite(peak).all() or not torch.isfinite(env.cost_hs).all()
                or torch.any(peak > 1e-4) or torch.any(sim.ag_inv < -1e-4 * env.Q)
                or torch.any(sim.ag_vol > sim.ag_inv + 1e-4 * env.Q)):
            raise ValueError(f"Inventory or fill reconciliation failed at epoch {epoch}")
        if halted_fill is not None and (torch.any(sim.ag_vol != 0) or not torch.equal(sim.fill_vol, halted_fill)):
            raise ValueError("Execution after simulated halt")
    import pandas as pd
    data = {"asset": [env.tab.names[i] for i in sim.asset.cpu()], "day": env.win_meta[:, 0].astype(int),
            "T": env.T, "q_frac": env.q_frac, "is_hs": env.cost_hs, "remaining_fraction": sim.ag_inv / env.Q,
            "max_inventory_error": peak, "beyond_ten": sim.ep_beyond, "opening_level_units": sim.lvl_size, **sim.counts}
    return pd.DataFrame({k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in data.items()})


def frozen_draws(path, env, spec, kref):
    """Reuse the recorded parent orders, independent of CPU transcendental rounding."""
    import pandas as pd
    frame = pd.read_parquet(path, columns=["asset", "T", "q_frac", "kappa", "eval_set"])
    expected = [env.tab.names[i] for i in env.asset.cpu().tolist()]
    if frame.asset.tolist() != expected or not frame.eval_set.eq(spec["name"]).all():
        raise ValueError("Saved draws do not match this replay batch")
    horizon, size, budget = (torch.tensor(frame[k].to_numpy(), dtype=torch.float32) for k in ("T", "q_frac", "kappa"))
    if (not torch.isfinite(horizon).all() or not (horizon > 0).all() or not torch.isfinite(size).all()
            or not ((size > 0) & (size <= 1)).all() or not (budget == kref).all()):
        raise ValueError("Invalid saved horizon, order size or risk budget")
    return horizon, size, budget


@torch.no_grad()
def main():
    import harness as H
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", choices=("calibrated", "limits", "halt", "paced"))
    p.add_argument("spec", type=Path)
    p.add_argument("depth", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=Path, help="archived parent orders for exact cross-host pairing")
    args = p.parse_args()
    cfg = H.load_config()
    spec = json.loads(args.spec.read_text())
    selected = json.loads(args.selection.read_text())
    names = [selected["ac_val"]["policy"]] + [
        f"trun:w1c_{selected['arm']}_s{i}_it{selected['iteration']}" for i in range(10)]
    fit = json.loads(args.fit.read_text())["stocks"]
    cls = audit_class(make_deep_sim_class(H.ImpactReplaySim), fit, args.scenario)
    env = build_env(H, cfg, spec, 4096, args.depth, cls)
    kref = H.kappa_range()["k_ref"]
    draws = frozen_draws(args.draws, env, spec, kref) if args.draws else H._draws(cfg, 4096, spec, kref, env)
    folder = args.out / args.scenario
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        policy = H.policy_from(name, folder)
        df = run(policy, env, draws, args.scenario)
        with TemporaryDirectory(dir=folder) as tmp:
            tmp_path = Path(tmp) / "episodes.parquet"
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, folder / f"{name}.parquet")
        print(name, len(df), float(df.max_inventory_error.max()), flush=True)


if __name__ == "__main__":
    main()
