# BRACE v3 research implementation

BRACE trains a CVaR-constrained order-execution policy against simulated order flow and evaluates execution cost on recorded limit-order books. This checkout contains the v2 simulator and policy stack, the v3 deep-book implementation, and the W1c experiment. The companion study stores the licensed data, fitted models, episode windows, plans and published outputs outside Git. The original study and the A13 replay harness are required to reproduce the complete experiment.

## Verify the implementation

Use the study’s Python 3.11 environment with the packages in `requirements.txt`. On the cluster the environment is `/wd/users/s24124/BRACE/.venv`. CUDA tests exercise the installed driver. To include the optional compiled CPU replay test, install `requirements-replay.txt` into the evaluation environment. The LOBSTER parser check accepts the original INTC sample metadata via `BRACE_LOBSTER_META`.

```bash
export PYTHONPATH="$PWD/src"
export BRACE_LOBSTER_META=/wd/users/s24124/BRACE/data/processed/meta_INTC.json
/wd/users/s24124/BRACE/.venv/bin/python -m pytest -q tests
```

## Run the final W1c evaluation

On the IIT Mandi cluster, run the following from the v3 code checkout after the development snapshot evaluations finish. The selector verifies all 55 input files and freezes one choice. Repeating it must reproduce the stored choice. The launcher evaluates the selected seeds under the four deep-book refill conditions and registered replay. It submits the statistical report after the evaluation array succeeds. Missing early-training seeds are handled by the existing development workflow. The launcher can train missing final seeds.

```bash
/wd/users/s24124/BRACE/.venv/bin/python scripts/v3/w1c_select.py
bash scripts/v3/submit_w1c_final.sh
```

`BRACE_FAST_CPU_REPLAY=1` selects the compiled replay for eligible CPU simulations. It uses NumPy and Numba with PyTorch's original random draws. Set `BRACE_EXTRA_PYTHONPATH` if those optional packages are installed in a separate directory. GPU replay and step-by-step debugging use the tensor implementation. The bootstrap accepts `BRACE_BOOTSTRAP_DEVICE=cuda` in a GPU allocation. Keep the CPU setting in the supplied CPU Slurm wrapper.

The frozen choice, all validation candidates, 4,000 training updates, market-order depth counts and the full comparison table are in `../out/W1c/`. The paired tests and confidence intervals are in `../out/T15T17.json`. The evidence and its interpretation are in `../RESULTS.md`.

## Reproduce the numerical audit

The optional `eval_deep.py --registered-visible` mode uses the registered book walk for visible market orders at immediate refill. It writes to a distinct output directory. Run it on the original TWAP and ten BRACE seeds with the same fresh-day spec and deep windows as W1. Run `scripts/v3/check_visible_pricing.py` with `PYTHONPATH=src` to check the 0.0001 half-spread tolerance against the archived three-level replay. Published confirmatory results use the original impact pricing rule.
