"""Amendment A10 (configs/v2_prereg.yaml, 2026-11-20, exploratory): PPO on BRACE's training simulator (stack@qrr) and
fill diagnostics.

  python -m brace.exp.a10 lists   ->  logs/jobs_v2_{t10,ev10,ev10r,fd10,fd10q,fr10,fr10q}.jsonl

t10   train stack@qrr_s0..s4 (method stack, family qrr, BRACE's seeds; nothing else changes)
ev10  stack@qrr on every simulator set brace was evaluated on (DGX); ev10r the same on the replay sets (cluster CPU)
fd10  fill diagnostics on the simulator sets (DGX) for the fixed policies; fd10q the same for stack@qrr (after t10)
fr10  fill diagnostics on the replay sets (cluster CPU); fr10q the same for stack@qrr

fills_job re-runs the evaluation of eval_job (same environment, same warm-up, same episode draws) and only reads the
book's fill counters around the policy's own orders; the stored episode costs must come out unchanged (checked in
brace.v2report.a10).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

from brace.exp import v2 as V
from brace.exp.common import evaluate, kappa_range
from brace.utils.common import LOGS, RESULTS, get_logger, load_config, run_record

log = get_logger("a10")
SEEDS = list(range(5))
NEW = [V.rid("stack", "qrr", "", s) for s in SEEDS]                     # stack@qrr_s0..s4
FILL_DIR = RESULTS / "a10_fills"

# every set holding brace@qrr_s*.parquet on 2026-11-20: 50 simulator sets here + the risk-budget grid e8 (51), and the
# 12 replay sets (checked against the episode folders in check_sets)
def sim_sets(cfg):
    return (["v2_val"] + V.PRIMARY + V.day_sets(cfg) + V.UNSEEN + V.SHIFTS + V.MARKET_SETS + V.PERTURB
            + V.STD_SETS + V.STD_MARKET + ["v2_ho40_test", "v2_ho40_oot"])


REPLAY_SETS = V.REPLAY_SETS + ["rp_ho40_test", "rp_ho40_oot"]
FILL_SIM = ["v2_test", "v2_heldout_test", "e9_hivol", "e9_size", "v2_untouched_test", "v2_iex_test", "v2_iex_oot",
            "v2_chix_test", "v2_lob12"]
FILL_RP = ["rp_test", "rp_iex_test", "rp_chix_test"]


def fill_policies():
    r = []
    for m, fam in (("brace", "qrr"), ("brace_lik", "qrr"), ("brace_know", "qrr"), ("brace_mean", "qrr"),
                   ("brace_es", "qrr"), ("stack", "qr"), ("ddqn_place", "qr")):
        r += [V.rid(m, fam, "", s) for s in SEEDS]
    return r + [V.rid(m, "qrr", "", 0) for m in ("ac_cal", "ac_lo", "ac_lo_imb", "twap", "twap_l1")]


def _grid():
    kr = kappa_range()
    return [kr["k_lo"] + i * (kr["k_hi"] - kr["k_lo"]) / 9 for i in range(10)]


def lists(cfg):
    t10 = [V.train("stack", "qrr", s) for s in SEEDS]
    ev10, ev10r = [], []
    for name in sim_sets(cfg):
        n = 2 if name == "e5_knn" else len(NEW)
        for i in range(0, len(NEW), n):
            tg = f"a10_{i // n}"
            ev10.append(V.call(f"eval_{name}_{tg}", "eval_job", set_name=name, rids=NEW[i:i + n], tag=tg))
    for r in NEW:
        ev10.append(V.call(f"eval_e8_grid_{r}", "eval_job", set_name="e8", rids=[r], kappas=_grid(), tag=f"grid_{r}"))
    for name in REPLAY_SETS:
        ev10r.append(V.call(f"eval_{name}_a10_0", "eval_job", set_name=name, rids=NEW, tag="a10_0"))

    def fills(names, rids, n, tag0):
        out = []
        for name in names:
            for i in range(0, len(rids), n):
                tg = f"{tag0}{i // n}"
                out.append({"kind": "call", "module": "brace.exp.a10", "fn": "fills_job", "rid": f"a10fills_{name}_{tg}",
                            "kwargs": {"set_name": name, "rids": rids[i:i + n], "tag": tg}})
        return out
    fp = fill_policies()
    return {"t10": t10, "ev10": ev10, "ev10r": ev10r,
            "fd10": fills(FILL_SIM, fp, 8, "p"), "fd10q": fills(FILL_SIM, NEW, 5, "q"),
            "fr10": fills(FILL_RP, fp, 8, "p"), "fr10q": fills(FILL_RP, NEW, 5, "q")}


# ------------------------------------------------------------------ fill diagnostics
class FillTap:
    """Reads the book's fill counter around the policy's own orders. Changes no state and draws no random numbers:
    it wraps the instance methods agent_market / agent_limit / run_until of the simulator and step / reset of the env."""

    def __init__(self, env):
        self.env, s = env, env.sim
        self._mk, self._lim, self._run = s.agent_market, s.agent_limit, s.run_until
        self._step, self._reset = env.step, env.reset
        s.agent_market, s.agent_limit, s.run_until = self.market, self.limit, self.run_until
        env.step, env.reset = self.step, self.reset
        self.after_run = False

    def reset(self, *a, **kw):
        out = self._reset(*a, **kw)
        s = self.env.sim
        z = torch.zeros_like(s.fill_vol)
        self.v0 = s.fill_vol.clone()
        self.mo, self.cleanup, self.posted = z.clone(), z.clone(), z.clone()
        self.after_run = False
        return out

    def step(self, *a, **kw):
        self.after_run = False
        return self._step(*a, **kw)

    def run_until(self, *a, **kw):
        out = self._run(*a, **kw)
        self.after_run = True                 # a market order after this point in a step is the forced clean-up
        return out

    def market(self, size, mask, *a, **kw):
        s = self.env.sim
        v0 = s.fill_vol.clone()
        out = self._mk(size, mask, *a, **kw)
        dv = s.fill_vol - v0
        if self.after_run:
            self.cleanup = self.cleanup + dv
        else:
            self.mo = self.mo + dv
        return out

    def limit(self, size, lvl, mask, *a, **kw):
        self.posted = self.posted + torch.where(mask, size, torch.zeros_like(size))
        return self._lim(size, lvl, mask, *a, **kw)

    def frame(self):
        tot = self.env.sim.fill_vol - self.v0
        return {"vol_total": tot, "vol_mo": self.mo, "vol_cleanup": self.cleanup, "vol_lim": tot - self.mo - self.cleanup,
                "vol_posted_lim": self.posted}


def fills_job(cfg, set_name: str, rids: list, tag: str = ""):
    """eval_job with a FillTap: same environment, warm-up and draws; writes results/a10_fills/<set>/<rid>.parquet."""
    from brace.baselines.schedules import SchedulePolicy
    from brace.exp.common import load_policy
    from brace.exp.evaluation import _draws, eval_sets, make_eval_env
    from brace.exp.methods import policy_path
    from brace.utils.common import DEVICE
    spec = eval_sets(cfg)[set_name]
    full = set_name.removeprefix("fu_").removeprefix("d_") in ("e4", "e8") or set_name.startswith(("n25_", "v2_", "rp_"))
    B = cfg["eval"]["n_episodes"] if full else cfg["eval"]["n_episodes"] // 2
    out_dir = (Path(os.environ["BRACE_A10_FILL_DIR"]) if os.environ.get("BRACE_A10_FILL_DIR") else FILL_DIR) / set_name   # test runs
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rids if not (out_dir / f"{r}.parquet").exists()]
    rec = f"a10fills_{set_name}_{tag}"
    if not todo:
        run_record("calls", rec, cfg, "done", {"n": 0})
        return
    env = make_eval_env(cfg, spec, B)
    k = kappa_range()["k_ref"]
    if cfg.get("v2"):                         # the same discarded warm-up as eval_job (shared draws)
        evaluate(SchedulePolicy("twap", 0), env, _draws(cfg, B, spec, k, env))
    tap = FillTap(env)
    missing = []
    for rid in todo:
        if (out_dir / f"{rid}.parquet").exists():
            continue
        p = policy_path(rid)
        if not p.exists():
            missing.append(rid)
            continue
        pol = load_policy(p, dev=DEVICE, greedy=True)
        df = evaluate(pol, env, _draws(cfg, B, spec, k, env))
        for c, v in tap.frame().items():
            df[c] = v.cpu().numpy()
        df["Q"] = env.Q.cpu().numpy()
        df["kappa"] = k
        df["run_id"] = rid
        df["eval_set"] = set_name
        tmp = out_dir / f".{rid}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out_dir / f"{rid}.parquet")
        sh = df[["vol_mo", "vol_lim", "vol_cleanup"]].div(df.vol_total.clip(lower=1e-12), axis=0).mean()
        log.info(f"fills {set_name} {rid}: mean_hs={df.is_hs.mean():.3f} mo={sh.vol_mo:.3f} lim={sh.vol_lim:.3f} "
                 f"cleanup={sh.vol_cleanup:.3f}")
    if missing:
        raise RuntimeError(f"{set_name}: {len(missing)} policies not trained yet: {missing}")
    run_record("calls", rec, cfg, "done", {"n": len(todo)})


def check_sets(cfg):
    """The sets of ev10 / ev10r are exactly the sets holding brace@qrr_s0..s4 results (run where the episodes are)."""
    from brace.exp.evaluation import EP_DIR
    have = {d.name for d in EP_DIR.iterdir() if d.is_dir() and all((d / f"brace@qrr_s{s}.parquet").exists() for s in SEEDS)}
    mine = set(sim_sets(cfg)) | {"e8"} | set(REPLAY_SETS)
    assert have == mine, (sorted(have - mine), sorted(mine - have))
    return len(have)


if __name__ == "__main__":
    if sys.argv[1:] == ["lists"]:
        cfg = load_config()
        print("sets checked:", check_sets(cfg))
        LOGS.mkdir(parents=True, exist_ok=True)
        for kk, v in lists(cfg).items():
            with open(LOGS / f"jobs_v2_{kk}.jsonl", "w") as f:
                for j in v:
                    f.write(json.dumps(j) + "\n")
            print(kk, len(v))
