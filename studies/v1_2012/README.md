# BRACE: constrained adversarial simulation for robust optimal execution

Executable implementation of the experimental design in *"BRACE — Literature Review, Alternatives
Analysis & Experimental Design"* (9 Nov 2026). The revised BRACE method:

- trains an execution policy against a **knowledge- and likelihood-constrained adversarial
  order-flow simulator**: a queue-reactive (QR) core times a bounded neural residual, perturbed by an
  adversary that must keep held-out likelihood, a published impact band and no round-trip arbitrage;
- evaluates it with an **exploitation-detection protocol**: transfer regret across held-out simulator
  families, plus injected artifacts with known ground truth.

| Document | Contents |
|---|---|
| `REPORT.md` | Results, claims → evidence mapping, statistical findings |
| `AUDIT.md` | Implementation audit: completed / partial / not executed, every deviation from the PDF, limitations |
| `configs/base.yaml` | Every parameter (values marked `SCALED` differ from the PDF for compute or data reasons) |
| `configs/prereg.yaml` | Pre-registered thresholds, frozen before any test-split evaluation |

## Installation

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt          # or: conda env create -f environment.yml
```

Tested on 2× GTX 1080 Ti (11 GB, sm_61), CUDA 12.1 wheels, driver 580, 12 CPU cores, 62 GB RAM.
The simulator relies on CUDA graphs (no Triton or `torch.compile`, which do not support Pascal GPUs).

## Data (free sources only)

| Dataset | Location | Retrieval |
|---|---|---|
| LOBSTER free sample files, 2012-06-21, 10 levels: AAPL, AMZN, GOOG, INTC, MSFT | `data/raw/lobster/` | lobsterdata.com sample links were not reachable after the site redesign, so the files came from the public mirror `huggingface.co/datasets/totalorganfailure/lobster-data` (2026-11-10). See `data/raw/lobster/SOURCE.txt`. |
| Tardis.dev Coinbase SOL-USD incremental L2 + trades, 2024-03-01 (free first-of-month) | `data/raw/tardis/` | `datasets.tardis.dev/v1/coinbase/{incremental_book_L2,trades}/2024/03/01/SOL-USD.csv.gz` |
| Published impact studies (Tóth 2011; Bucci 2019; Sato & Kanazawa 2025) | `configs/base.yaml: impact_band` | Band values transcribed from the papers' reported ranges; to be confirmed in Phase 1 |

Raw LOBSTER data must not be redistributed: the repository ships code, configs, hashes and derived
results only.

```bash
mkdir -p data/raw/lobster && cd data/raw/lobster
for t in INTC MSFT AAPL AMZN GOOG; do for k in message orderbook; do
  curl -L -O "https://huggingface.co/datasets/totalorganfailure/lobster-data/resolve/main/LOBSTER_SampleFile_${t}_2012-06-21_10/${t}_2012-06-21_34200000_57600000_${k}_10.csv"
done; done
```

## Running everything

```bash
python scripts/run_all.py                                # all phases, both GPUs, 2 processes per GPU
python scripts/run_all.py train eval --gpus 0,1 --per-gpu 2   # selected phases
python scripts/monitor.py --every 60                     # CPU / RAM / GPU / job progress -> logs/monitor.csv
python -m pytest -q tests                                # unit tests (matching, score gradient, stats, parser)
python scripts/make_report.py                            # analyses -> metrics, figures, tables
```

| Phase | What it does | Main outputs |
|---|---|---|
| `data` | LOBSTER → QR event streams (5B filters, p_ref, binning, AES); Tardis → QR events | `data/processed/events_*.parquet`, `meta_*.json` |
| `calibrate` | All simulator families on the train split; θ/θ_reinit/stationarity fit; ε block bootstrap; test / val / high-vol / crypto simulators | `data/processed/sim_params_*.pt`, `results/calibration/` |
| `prior` | AWR behaviour prior over 10 experts; κ range | `checkpoints/prior.pt`, `results/prior/kappa_range.json` |
| `sim` | E0 recovery, E1 fidelity, E2 impact, E3 adversary harm–plausibility grid | `results/e00..e03/` |
| `train` | ≈180 training runs (E0, E4–E13) through a resumable GPU job queue | `checkpoints/policies/*.pt`, `results/runs/` |
| `eval` | Frozen policies × evaluation sets, common random numbers | `results/episodes/<set>/<run>.parquet` |
| `special` | E6 prior divergence, E7 belief traces, E12 Sobol, E13 post-hoc adversaries, E14, E15 replay, F23–F25 data | `results/` |
| `report` | Statistics, figures F1–F26, tables T1–T17 | `results/metrics`, `results/figures`, `results/tables`, `paper/` |

Every job is idempotent: a run whose record in `results/runs/<exp>/<id>.json` says `done` is
skipped. Training checkpoints (policy, critic, λ(κ), adversary Φ, optimiser and RNG states) are
written every 5 iterations, and an interrupted run resumes from them.

## Code map (PDF → code)

| PDF element | Module |
|---|---|
| Preprocessing 5B (filters, event mapping, AES, padding, leakage rules) | `src/brace/data/lobster.py`, `src/brace/data/tardis.py` |
| QR core (Huang et al. 2015); θ, θ_reinit fitted to volatility | `src/brace/calib/qr_calib.py`, `calib/fit.py::fit_theta` |
| Residual λ = λ^QR·exp(b tanh g), GRU O(1)/event, MLE on anonymous trades | `sim/models.py::QRRModel`, `calib/fit.py::fit_rnn` |
| ε by bootstrap of the fit | `calib/fit.py::epsilon_bootstrap` |
| Constrained adversary J_adv (likelihood, impact band, round trip), score-function gradient | `src/brace/adv/adversary.py`, `eval/impact.py` |
| Vectorised event simulator (queue position, matching, depletion, artifacts) | `src/brace/sim/core.py` |
| Simulator families: QR, QR-Hawkes, sd-Hawkes, MDQR-lite, QR-R, generative, KNN, agent-based, regime | `src/brace/sim/models.py` |
| Execution env (actions, IS, participation cap, q_N = 0) | `src/brace/sim/env.py` |
| Behaviour prior (AWR) + bounded logit residual; switching belief; history-state critic | `policy/prior.py`, `policy/networks.py` |
| CVaR Lagrangian with λ(κ), ν(κ), state augmentation, PID dual | `policy/cvar.py`, `policy/ppo.py` |
| Baselines 5D (TWAP … A11 CMA-ES, DDQN, PPO+DR, LN-AC, A3, A4, MOPO, RAMBO-style) | `baselines/`, `exp/methods.py` |
| Run matrix of E0–E13 | `src/brace/exp/plan.py` |
| Evaluation sets (CRN) | `exp/evaluation.py`, `exp/special_eval.py`, `eval/replay.py` (E15) |
| Statistics 5F (bootstrap, Welch, MW, Wilcoxon, Holm, BH, Hedges g, Cliff δ, TOST, DeLong) | `src/brace/stats/tests.py` |
| Analyses E4–E13 | `src/brace/exp/analysis.py`, `exp/extras.py` |
| Figures F1–F26, tables T1–T17 | `src/brace/viz/figures.py`, `viz/tables.py` |
