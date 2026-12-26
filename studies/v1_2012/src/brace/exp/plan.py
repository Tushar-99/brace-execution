"""Experiment plan: every training job of E0 and E4-E13 (single source of truth for the run matrix).
Each entry: (method, family, seed, overrides, tag, experiments-it-serves)."""
from __future__ import annotations

ARTIFACTS = {"instant_refill": {"instant_refill": True}, "stale_price": {"stale_price": 30.0},
             "deterministic_flow": {"deterministic_flow": True}, "deep_fill": {"deep_fill": 0.02}}
SCHEDULE_METHODS = ["twap", "vwap", "pov", "twap_l1", "cj", "imb", "ac_cal", "ow", "a9_kl", "a9_amb", "best_expert"]
E4_LEARNED = ["a11", "ddqn_place", "ppo_mv", "ppo_dr", "lnac", "a3", "a4", "mopo", "rambo", "brace_lik", "brace"]
E5_ROWS = [("stack", "qr"), ("stack", "hawkes"), ("stack", "mdqr"), ("stack", "gen"), ("stack", "qrr"),
           ("brace_lik", "qrr"), ("brace", "qrr"), ("a3", "qrr"), ("a4", "qrr"), ("mopo", "qrr"), ("rambo", "qrr"),
           ("ppo_dr", "qrr")]
TEST_FAMILIES = ["qr", "hawkes", "sdhawkes", "mdqr", "qrr", "gen", "knn", "abm"]
HELDOUT_FAMILIES = ["knn", "abm", "gen"]
KAPPA_FIXED_FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]


def job(method, family="qrr", seed=0, overrides=None, tag="", exps=()):
    return {"kind": "train", "method": method, "family": family, "seed": seed, "overrides": overrides or {},
            "tag": tag, "exps": list(exps)}


def training_jobs(cfg, kr=None):
    S = cfg["eval"]["seeds_main"]
    SA = cfg["eval"]["seeds_ablation"]
    J = []
    # E0: Espana et al. reproduction (DDQN market orders only, in QR)
    J += [job("ddqn_mo", "qr", s, exps=["E0"]) for s in S]
    # E4 schedules (deterministic; validation selection) and learned methods
    J += [job(m, "qrr", 0, exps=["E4"]) for m in SCHEDULE_METHODS]
    J += [job(m, "qrr", s, exps=["E4", "E5"]) for m in E4_LEARNED for s in S]
    # E5 rows (stack in each training family) + oracles in every test family
    J += [job(m, f, s, exps=["E5"]) for (m, f) in E5_ROWS if m == "stack" for s in S]
    for f in TEST_FAMILIES:
        if f not in ("qr", "hawkes", "mdqr", "gen", "qrr"):
            J += [job("stack", f, s, exps=["E5-oracle"]) for s in SA]
        J.append(job("a11", f, 0, exps=["E5-oracle"]))
    # E6: policies trained on artifact-injected simulators (+ clean ones already above)
    for name, art in ARTIFACTS.items():
        for m in ("stack", "ppo_mv", "a11"):
            for s in SA:
                J.append(job(m, "qrr", s, {"artifacts": art}, tag=f"art_{name}", exps=["E6"]))
    # E7: latent regimes and belief
    for b, extra in (("oracle", {}), ("switching", {}), ("varibad", {}), ("none", {}), ("none", {"memoryless": True})):
        tag = "mem" if extra.get("memoryless") else f"bel_{b}"
        J += [job("stack", "regime", s, {"belief": b, **extra}, tag=tag, exps=["E7"]) for s in S]
    # E8: per-kappa policies, alpha=0.90 kappa-conditioned, mean-variance shaped RL
    if kr is not None:
        for fr in KAPPA_FIXED_FRACS:
            k = kr["k_lo"] + fr * (kr["k_hi"] - kr["k_lo"])
            J += [job("stack", "qrr", s, {"fixed_kappa": round(k, 4)}, tag=f"kappa{fr}", exps=["E8"]) for s in SA]
    J += [job("stack", "qrr", s, {"alpha": 0.90}, tag="alpha090", exps=["E8"]) for s in SA]
    for eta in (0.5, 8.0):
        J += [job("ppo_mv", "qrr", s, {"inv_penalty": eta}, tag=f"eta{eta}", exps=["E8"]) for s in SA]
    # E10: behaviour prior and residual
    for bp in (0.5, 1.0, 4.0):
        J += [job("stack", "qrr", s, {"b_pi": bp}, tag=f"bpi{bp}", exps=["E10", "E12"]) for s in S]
    J += [job("stack", "qrr", s, {"mode": "scratch"}, tag="scratch", exps=["E10", "E11"]) for s in S]
    J += [job("stack", "qrr", s, {"mode": "kl"}, tag="kl", exps=["E10", "E11"]) for s in S]
    # E11 ablations
    J += [job("stack", f, s, exps=["E11"]) for f in ("qrr_unbounded", "qrr_notrade", "qrr_agentflag") for s in SA]
    J += [job(m, "qrr", s, exps=["E11"]) for m in ("brace_know", "brace_mean") for s in SA]
    for tag, ov in (("bel_none", {"belief": "none"}), ("bel_varibad", {"belief": "varibad"}),
                    ("critic_sym", {"critic": "symmetric"}), ("critic_state", {"critic": "state"}),
                    ("shaped", {"no_constraint": True, "inv_penalty": 2.0}), ("noaug", {"no_aug": True}),
                    ("nodeep", {"no_deep": True})):
        J += [job("stack", "qrr", s, ov, tag=tag, exps=["E11"]) for s in SA]
    # E12 one-at-a-time sensitivity of the full method (validation simulators), seed 0
    for tag, ov in (("eps0.5", {"eps_mult": 0.5}), ("eps2", {"eps_mult": 2.0}), ("bpi1", {"b_pi": 1.0}),
                    ("bpi4", {"b_pi": 4.0}), ("alpha090", {"alpha": 0.90}), ("kadv1", {"adv_every": 1}),
                    ("kadv6", {"adv_every": 6}), ("advlr0.02", {"adv_lr": 0.02}), ("advlr0.15", {"adv_lr": 0.15}),
                    ("mu0.3", {"mu_scale": 0.3}), ("mu3", {"mu_scale": 3.0}), ("dual0.3", {"dual_scale": 0.3}),
                    ("dual3", {"dual_scale": 3.0})):
        J.append(job("brace", "qrr", 0, ov, tag=f"sens_{tag}", exps=["E12"]))
    return J
