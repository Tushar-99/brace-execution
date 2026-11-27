"""A9b: the same replay on CPU and on GPU (64 episodes, CSCO and PEP, test days): TWAP, PPO, BRACE, PPO then ES.
Result 2026-11-19 (n65, GTX 1080 Ti vs CPU): TWAP and PPO-then-ES identical; PPO 91 % and BRACE 47 % of episodes identical
(near-tied greedy decisions flip with CPU / GPU arithmetic; means 3.477 vs 3.496 and 3.654 vs 3.677 hs). Every replay
evaluation therefore runs on one device (CPU, cluster nodes)."""
import sys, time, json
sys.path.insert(0, "/wd/users/s24124/BRACE_v2/full_implementation/src")
import numpy as np, torch
from brace.utils.common import load_config
from brace.exp.evaluation import eval_sets
from brace.exp.common import episode_draws, evaluate, load_policy
from brace.exp.methods import policy_path
from brace.baselines.schedules import SchedulePolicy
from brace.replay.replay import make_replay_env
cfg = load_config(); B = 64
spec = dict(eval_sets(cfg)["rp_test"]); spec["assets"] = ["CSCO", "PEP"]; spec["name"] = "check_rp_test_CSCO-PEP"
draws = episode_draws(cfg, B, spec["seed"])
out = {}
for dev in ("cpu", "cuda"):
    env = make_replay_env(cfg, spec, B, device=dev)
    evaluate(SchedulePolicy("twap", 0), env, draws)          # warm-up as in eval_job
    for rid in ["twap", "stack@qr_s0", "brace@qrr_s0", "ppo_es@qr_s0"]:
        pol = SchedulePolicy("twap", 0) if rid == "twap" else load_policy(policy_path(rid), dev=dev, greedy=True)
        t0 = time.time(); df = evaluate(pol, env, draws); dt = time.time() - t0
        out.setdefault(rid, {})[dev] = (df.is_hs.values, dt)
for rid, d in out.items():
    a, ta = d["cpu"]; b, tb = d["cuda"]
    print(f"{rid:14s} cpu {a.mean():.4f} ({ta:.0f}s)  gpu {b.mean():.4f} ({tb:.0f}s)  max|diff| {np.abs(a-b).max():.2e}  equal {np.mean(np.abs(a-b) < 1e-4):.2f}")
