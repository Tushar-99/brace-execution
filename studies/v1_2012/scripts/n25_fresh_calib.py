"""Stage D of the Nasdaq 2025 study (BRACE_N25/configs/n25_search.yaml, stage_d.fresh_confirmation_set): build the
test-day simulator of the fresh confirmation stocks in BRACE_ROOT=BRACE_N25F with the study's own procedure.
  python scripts/n25_fresh_calib.py data <TICKER>   events of one stock from the rebuilt books (run one per stock)
  python scripts/n25_fresh_calib.py sim             QR tables + theta fit (training days), residual network fit (training
                                                    days, registered settings), then the test-period simulator (theta fit
                                                    on the test day from the training theta, residual fine-tuned on the
                                                    first 80% of the test day) -> data/processed/sim_params_test.pt
Only the qrr family is built (the only one the fresh set uses)."""
import sys
sys.path.insert(0, "src")
import torch
from brace.utils.common import load_config

if __name__ == "__main__":
    if sys.argv[1] == "data":
        from brace.data.itch import build_all
        build_all(load_config(overrides={"data": {"assets": [sys.argv[2]]}}))
        print("FRESH_DATA_DONE", sys.argv[2], flush=True)
    elif sys.argv[1] == "sim":
        from brace.calib import fit as F_
        from brace.calib import pipeline as PL
        cfg = load_config()
        rc = cfg["residual"]
        tab, ex = F_.build_tables(cfg, "train")
        th = F_.fit_theta(tab, ex, cfg, dev="cuda", cache_name="train")
        print("theta fit (train):", th, flush=True)
        PL.run_step("residual", cfg, tab, ex, "cuda")
        L = torch.load(PL.DATA_PROC / "fits" / "residual.pt")
        print("residual val_ll:", L["val_ll"], flush=True)
        P = {"tables": tab, "residual_hidden": rc["hidden"], "residual_b": rc["b"], "residual_unbounded_b": 8.0,
             "residual": L["state"]}
        torch.save(P, PL.DATA_PROC / "sim_params_train.pt")
        rep = PL.run(cfg, parts=("test",))
        print("test residual val_ll:", rep.get("test_residual_val_ll"), flush=True)
        print("FRESH_SIM_DONE", flush=True)
