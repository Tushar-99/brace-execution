"""X2 Part 2 (PLAN_X2.md): train plain BRACE (stack, PPO on QR) with the X2 placement actions (arm27) or the study's
actions (arm21), both with the X2 observation and a behaviour prior refitted in the arm's root.

  BRACE_ROOT=roots/x2a27|x2a21 python x2_train.py ARM prior          fit CKPT/prior.pt (study's kappa range kept)
  BRACE_ROOT=...               python x2_train.py ARM SEED [SEED ...]  train stack@qr_<ARM>_s<SEED>

Only the environment class and the expert set are replaced (module attributes); the study's code is unchanged.
"""
import sys

import torch

import brace.baselines.schedules as SC
import brace.exp.methods as M
import brace.policy.prior as PR
import brace.sim.factory as FA
from x2_env import XExecEnv, XSchedule


class X21Env(XExecEnv):
    """X2 observation, the study's 21 actions."""

    def _x_init(self):
        pass


def setup(arm):
    cls = {"a27": XExecEnv, "a21": X21Env}[arm]
    FA.ExecEnv = cls
    M.ExecEnv = cls
    base = SC.expert_set

    def experts():
        E = base()
        if arm == "a27":
            E["twap_cap"] = XSchedule("twap", "cap")
            E["twap_l1_keep"] = XSchedule("twap", "l1_keep")
            E["ac2_cap"] = XSchedule("ac", "cap", kappaT=2.0)
        return E

    PR.expert_set = experts
    return cls


def fit_prior(arm):
    from brace.exp.common import save_policy, train_sampler
    from brace.utils.common import CKPT, load_config, save_json, set_seed, RESULTS
    cfg = load_config()
    set_seed(0)
    P = FA.load_params("train")
    env = FA.make_env("qrr", P, cfg, cfg["data"]["train_assets"], 1024, seed=777)
    assert env.n_actions == (27 if arm == "a27" else 21) and env.OBS_DIM == 27, (env.n_actions, env.OBS_DIM)
    net, summary = PR.fit_prior(env, train_sampler(cfg), n_batches=4, epochs=40,
                                temperature=cfg["policy"]["awr_temperature"], seed=0)
    save_policy(CKPT / "prior.pt", "prior", {"d_obs": env.OBS_DIM, "n_actions": env.n_actions},
                state=net.state_dict(), meta={"experts": summary, "x2_arm": arm})
    save_json({"arm": arm, "experts": summary}, RESULTS / "prior" / f"x2_prior_{arm}.json")
    print("prior", arm, {k: round(v["mean_hs"], 3) for k, v in summary.items()}, flush=True)


def main(arm, *args):
    setup(arm)
    if args[0] == "prior":
        return fit_prior(arm)
    from brace.utils.common import code_version, load_config
    cfg = load_config()
    for s in args:
        rid = M.train_method(cfg, "stack", "qr", int(s), None, arm)
        print(f"TRAINED {rid} code={code_version()}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
