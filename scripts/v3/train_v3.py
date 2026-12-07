"""v3 phase 2 training (PLAN_V3_phase2.md), run on the DGX with BRACE_ROOT = a v3 root.

  python train_v3.py prior_w6      W6 prior: the v2 prior fit (fit_prior_job settings) with brace.v3.baselines
                                   extended_expert_set; writes $BRACE_ROOT/checkpoints/prior.pt; the kappa range file is
                                   NOT rewritten (the v2 range stays, so the CVaR-budget input keeps its meaning)
  python train_v3.py ARM SEED      ARM in ARMS below; the study's config, budgets and prior of the root
"""
import sys

ARMS = {"w6": ("stack", "qr", "w6", None),                 # BRACE (stack@qr) on the W6 prior
        "brace": ("brace", "qrr", "", None),                # adversarial BRACE, more seeds (W2b)
        "stackqrr": ("stack", "qrr", "", None),             # its no-adversary twin (W2b)
        "eps0.5": ("brace", "qrr", "eps0.5", {"eps_mult": 0.5}),     # adversary budget dose-response (W2c)
        "eps2": ("brace", "qrr", "eps2", {"eps_mult": 2.0}),
        "eps4": ("brace", "qrr", "eps4", {"eps_mult": 4.0}),
        "vwap": ("stack", "qr", "vwap", None),                # W3b: BRACE trained on the VWAP-relative cost
        "eqb": ("stack", "qr", "eqb", {"iterations": 215})}   # L9: BRACE with the training orders of BRACE + SNES (amend 4)


def prior_w6():
    import brace.policy.prior as PR
    from brace.exp.common import save_policy, train_sampler
    from brace.sim.factory import load_params, make_env
    from brace.utils.common import CKPT, RESULTS, load_config, set_seed
    from brace.v3.baselines import extended_expert_set
    assert (RESULTS / "prior" / "kappa_range.json").exists(), "copy the v2 kappa range into the root first"
    p = CKPT / "prior.pt"
    assert not p.is_symlink(), "the W6 root must not link the v2 prior"
    PR.expert_set = extended_expert_set
    cfg = load_config()
    set_seed(0)
    P = load_params("train")
    env = make_env("qrr", P, cfg, cfg["data"]["train_assets"], 1024, seed=777)
    net, summary = PR.fit_prior(env, train_sampler(cfg), n_batches=4, epochs=40,
                                temperature=cfg["policy"]["awr_temperature"], seed=0)
    save_policy(p, "prior", {"d_obs": env.OBS_DIM, "n_actions": env.n_actions}, state=net.state_dict(),
                meta={"experts": summary, "v3": "W6 extended experts (AC kT 3, 6; MMM kT 3)"})
    print({k: {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)} for k, v in summary.items()}, flush=True)


def _cpu_defaults():
    """amend 5, CPU only: brace functions whose device/dev argument defaults to "cuda" get "cpu" instead (the library
    was written for the DGX; callers on the training path rely on those defaults). Not called on the DGX."""
    import importlib
    import inspect
    import pkgutil
    import brace
    n = 0
    for info in pkgutil.walk_packages(brace.__path__, "brace."):
        try:
            mod = importlib.import_module(info.name)
        except Exception:                                        # optional modules (other data sources) may not import
            continue
        for obj in list(vars(mod).values()):
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            fns = [obj] if inspect.isfunction(obj) else ([v for v in vars(obj).values() if inspect.isfunction(v)]
                                                         if inspect.isclass(obj) else [])
            for f in fns:
                d = f.__defaults__
                if d and any(isinstance(x, str) and x == "cuda" for x in d):
                    f.__defaults__ = tuple("cpu" if isinstance(x, str) and x == "cuda" else x for x in d)
                    n += 1
                k = f.__kwdefaults__
                if k and any(isinstance(x, str) and x == "cuda" for x in k.values()):
                    f.__kwdefaults__ = {a: ("cpu" if isinstance(x, str) and x == "cuda" else x) for a, x in k.items()}
                    n += 1
    return n


def train(arm, seed):
    from brace.exp.methods import train_method
    from brace.utils.common import DEVICE, code_version, load_config     # DEVICE: $BRACE_DEVICE, default cuda (amend 5)
    method, family, tag, ov = ARMS[arm]
    if arm == "vwap":
        import os
        os.environ["BRACE_V3_OBJECTIVE"] = "vwap"               # read by brace.sim.env.ExecEnv.step (opt-in)
    cfg = load_config()
    if DEVICE == "cpu":
        print(f"cpu defaults: {_cpu_defaults()} functions", flush=True)
    print(f"{arm} seed {seed}: method={method} family={family} tag={tag} overrides={ov} device={DEVICE} "
          f"code={code_version()}", flush=True)
    print(f"TRAINED {train_method(cfg, method, family, seed, ov, tag, dev=DEVICE)}", flush=True)


if __name__ == "__main__":
    prior_w6() if sys.argv[1] == "prior_w6" else train(sys.argv[1], int(sys.argv[2]))
