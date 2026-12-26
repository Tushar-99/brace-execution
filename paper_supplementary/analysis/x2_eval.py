"""X2 (PLAN_X2.md) evaluation: run_eval.py on the X2 environment (27 actions), with the X2 placement schedules.

  python x2_eval.py EXP SET POLICIES [run_eval flags]       (same arguments and outputs as run_eval.py)

Extra policy names (everything else as harness.policy_from; study policies keep their 21-action indices):
  x:<kind>:<rule>[:tau]   kind twap | ac<kappaT> (e.g. ac2); rule cap | l1_keep | l1_keep_cap (x2_env.XSchedule)
  x2run:<rid>             a policy trained in the X2 root (roots/x2/checkpoints/policies/<rid>.pt)
"""
import os
import sys
from pathlib import Path

import harness as H
import run_eval
import x2_env

X2_CKPT = Path(os.environ.get("X2_CKPT", "/wd/users/s24124/BRACE_v2/review_A13/roots/x2/checkpoints"))
_orig_policy_from = H.policy_from


def policy_from(name, out_dir=None):
    kind, arg = name.split(":", 1)
    if kind == "x":
        parts = arg.split(":")
        k, rule = parts[0], parts[1]
        tau = float(parts[2]) if len(parts) > 2 else 0.1
        if k == "twap":
            return x2_env.XSchedule("twap", rule, tau=tau)
        if k.startswith("ac"):
            return x2_env.XSchedule("ac", rule, kappaT=float(k[2:]), tau=tau)
        raise ValueError(name)
    if kind == "x2run":
        return CountingPolicy(H.load_policy(X2_CKPT / "policies" / f"{arg}.pt", dev=H.DEVICE, greedy=True), name)
    return _orig_policy_from(name, out_dir)


class CountingPolicy:
    """Wraps a trained policy; counts its decisions by placement (wait, MO, L1-L3, CAP, KEEP) and writes them to
    <out>/actions_<name>.json after the episode batch (PLAN_X2.md Q4: share of decisions using CAP or KEEP)."""

    LABELS = {0: "MO", 1: "L1", 2: "L2", 3: "L3", 4: "CAP", 5: "KEEP"}

    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def reset(self, env):
        self.counts = {k: 0 for k in ("wait", "MO", "L1", "L2", "L3", "CAP", "KEEP")}
        return self.inner.reset(env)

    def act(self, env, obs):
        import json
        a = self.inner.act(env, obs)
        if not isinstance(a, tuple):
            al = a.to(env.dev).long()
            plc = env.p_tab[al]
            self.counts["wait"] += int((al == 0).sum())
            for c, lab in self.LABELS.items():
                self.counts[lab] += int(((plc == c) & (al != 0)).sum())
            if env.k == env.N - 1 and OUT_DIR[0] is not None:
                (OUT_DIR[0] / f"actions_{self.name}.json").write_text(json.dumps(self.counts, indent=1))
        return a


OUT_DIR = [None]


def make_env(cfg, spec, B, half_life=None):
    return x2_env.x_replay_env(cfg, spec, B, half_life)


def _policy_from_with_dir(name, out_dir=None):
    OUT_DIR[0] = out_dir
    return policy_from(name, out_dir)


H.policy_from = _policy_from_with_dir
H.make_env = make_env

if __name__ == "__main__":
    run_eval.main()
